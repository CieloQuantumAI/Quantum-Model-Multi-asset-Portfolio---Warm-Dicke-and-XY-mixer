"""Alg 11 -- readout + metrics.

Sub-100% concentration is fine: Pr[hit in M shots] = 1 - (1-p1)^M, so at
p1 = 76.9% four shots already give 99%. Concentration is an efficiency
metric, never a correctness risk -- readout always keeps the best feasible
sample it saw, polished or not.
"""
from dataclasses import dataclass

import numpy as np


def make_feasible(n, K, classes, caps, floors, tol=1e-9):
    """Feasibility = correct cardinality AND within-guardrail class weights.
    In XY mode P(exactly K) == 1.0 structurally, so this reduces to a
    guardrail-only filter in practice; in X mode cardinality is not
    guaranteed and this filter also enforces it.
    """
    def feasible(s):
        b = np.array([(s >> q) & 1 for q in range(n)])
        k = int(b.sum())
        if k != K:
            return False
        w = b / k
        for g, idx in classes.items():
            w_g = w[idx].sum()
            cap_g = caps.get(g, 1.0)
            floor_g = floors.get(g, 0.0)
            if w_g > cap_g + tol or w_g < floor_g - tol:
                return False
        return True

    return feasible


def local_search_2swap(s0, t, n, K, feasible, max_passes=50):
    """Optional polish: repeatedly swap one held asset for one unheld asset
    if it strictly improves cost, O(K*(n-K)) evaluations per pass.
    """
    s = s0
    n_evals = 0
    for _ in range(max_passes):
        held = [q for q in range(n) if (s >> q) & 1]
        empty = [q for q in range(n) if not (s >> q) & 1]
        best_s, best_c = s, t[s]
        for h in held:
            for e in empty:
                s2 = (s & ~(1 << h)) | (1 << e)
                n_evals += 1
                if feasible(s2) and t[s2] < best_c:
                    best_s, best_c = s2, t[s2]
        if best_s == s:
            break
        s = best_s
    return s, n_evals


@dataclass
class ReadoutResult:
    s_star: int
    cost: float
    n_evals: int = 0  # only nonzero for the polished result


def readout(psi, t, M, feasible, rng, n, K, polish=True):
    """Alg 11. Sample M bitstrings from |psi|^2, keep the feasible ones,
    return the best-cost kept sample unpolished and (optionally) polished
    with a 2-swap local search, as SEPARATE results.
    """
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    N = len(psi)
    samples = rng.choice(N, size=M, p=probs)
    kept = [s for s in samples if feasible(s)]
    post_selection_rate = len(kept) / M

    if kept:
        s_star = min(kept, key=lambda s: t[s])
        unpolished = ReadoutResult(s_star=s_star, cost=float(t[s_star]))
    else:
        s_star = None
        unpolished = ReadoutResult(s_star=None, cost=float("inf"))

    if polish and s_star is not None:
        s_pol, n_evals = local_search_2swap(s_star, t, n, K, feasible)
        polished = ReadoutResult(s_star=s_pol, cost=float(t[s_pol]), n_evals=n_evals)
    else:
        polished = ReadoutResult(s_star=s_star, cost=unpolished.cost, n_evals=0)

    return unpolished, polished, post_selection_rate


def shots_for_confidence(p1, confidence=0.99):
    """ceil(log(1-confidence) / log(1-p1)); infinite if p1 == 0."""
    if p1 <= 0:
        return float("inf")
    if p1 >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - p1)))


def compute_metrics(psi, t, n, K, classes, caps, floors, optimum_s, M, rng,
                     polish=True, train_evals=0):
    """Reporting-layer metrics. This is the ONLY place P(optimum) is
    computed -- optimize.py never sees it (see optimize.py docstring).
    """
    feasible = make_feasible(n, K, classes, caps, floors)
    probs = np.abs(psi) ** 2

    p_optimum = float(probs[optimum_s])
    p_exactly_K = float(sum(probs[s] for s in range(len(psi)) if bin(s).count("1") == K))
    p_feasible = float(sum(probs[s] for s in range(len(psi)) if feasible(s)))

    unpolished, polished, post_selection_rate = readout(psi, t, M, feasible, rng, n, K, polish=polish)

    optimum_cost = float(t[optimum_s])
    gap_unpolished = unpolished.cost - optimum_cost if np.isfinite(unpolished.cost) else float("inf")
    gap_polished = polished.cost - optimum_cost if np.isfinite(polished.cost) else float("inf")

    return {
        "p_optimum": p_optimum,
        "p_feasible": p_feasible,
        "p_exactly_K": p_exactly_K,
        "post_selection_rate": post_selection_rate,
        "shots_99": shots_for_confidence(p_optimum, 0.99),
        "unpolished": unpolished,
        "polished": polished,
        "gap_unpolished": gap_unpolished,
        "gap_polished": gap_polished,
        "total_shots": M,
        "circuit_evals": train_evals,
        "polish_evals": polished.n_evals,
    }
