"""
portfolio_qaoa/adapter.py
=========================
The bridge that lets the quantum pipeline and the classical benchmark race on
exactly the same problem.

Before this file, `portfolio_qaoa` ran on `data.py` — the spec's invented 6-asset
toy (Fin-A, Tech-B, Bond-G, ...). The classical benchmark ran on the calibrated
ETF universes (VOO, BND, GLD, ...) at n = 8/16/25/31. The two shared no asset,
no mu, no Sigma, no K, so their outputs were not comparable.

This adapter replaces `data.py`'s role: it loads a universe through
`data.universe_loader.load_universe`, builds a single `ObjectiveSpec`, and hands
the quantum engine a cost table that is `spec.equal_weight_cost_table(...)` —
the SAME function the classical side scores with. Nothing about the quantum
algorithms changes; only where the numbers come from.

Three things this guarantees
----------------------------
1. Identical instance. Both pipelines read mu, Sigma, class_groups, guardrails,
   K and lambda from the one `ObjectiveSpec`.
2. Identical objective. The QAOA phase table is the classical cost function
   evaluated on equal-weight portfolios. They cannot drift; `verify_bridge.py`
   asserts it to 1e-12.
3. Honest handoff. `emit_quantum_result` writes the JSON that
   `classical.compare` re-scores through the SAME allocator, so the quantum
   subset gets weight-allocated exactly like every classical method. This closes
   the equal-weight vs bilevel gap: the QAOA picks the subset at equal weight,
   then the shared allocator does the inner weight solve.

Penalty note
------------
`data.py` hardcoded P = 0.4, tuned to the toy's cost scale. On the ETF universes
the feasible cost spread is ~0.078 and one asset over a class cap costs only
P*(1/K)^2, so P must exceed spread*K^2 (about 5 at n=16, ~11 at n=31) or the
optimizer can profitably violate a guardrail. `recommended_penalty()` computes
this from the actual spectrum instead of guessing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from data.universe_loader import load_universe
from portfolio.objective import ObjectiveSpec, RiskMode


@dataclass
class QAOAInstance:
    """
    Everything the quantum pipeline needs, all derived from one ObjectiveSpec.

    The fields mirror what `run.py`'s `build_instance` used to return from the
    toy `data.py`, so the rest of the pipeline barely changes — but every value
    now comes from the shared, calibrated universe.
    """
    spec: ObjectiveSpec
    universe: dict
    n: int
    K: int
    lam: float
    P: float
    names: List[str]
    mu: np.ndarray
    Sigma: np.ndarray
    sigma: np.ndarray                     # per-asset volatility, for warm_greedy
    classes: Dict[str, List[int]]         # class name -> asset indices (Alg 1 groups)
    caps: Dict[str, float]                # class name -> weight cap
    floors: Dict[str, float]              # class name -> weight floor
    t_xy: np.ndarray                      # cost table, XY mode (no cardinality penalty)
    t_x: np.ndarray                       # cost table, X mode (cardinality penalty on)
    s_star: int                           # bitstring of the equal-weight optimum
    ranked: List[Tuple[float, tuple]]     # (cost, combo) ascending, equal-weight
    feasible_spread: float                # feasible cost spread, for reporting

    # bookkeeping so nothing downstream has to recompute
    def summary(self) -> str:
        return (f"n={self.n} K={self.K} lambda={self.lam} P={self.P:.2f} "
                f"| spread={self.feasible_spread:.4f} "
                f"| optimum {[self.names[i] for i in _bits_to_idx(self.s_star, self.n)]} "
                f"cost {self.ranked[0][0]:.6f}")


def _bits_to_idx(s: int, n: int) -> List[int]:
    return [q for q in range(n) if (s >> q) & 1]


def _idx_to_bits(idx) -> int:
    s = 0
    for i in idx:
        s |= (1 << int(i))
    return s


def _split_guardrails(spec: ObjectiveSpec) -> Tuple[Dict[str, List[int]], Dict[str, float], Dict[str, float]]:
    """
    Translate the spec's class guardrails into the (classes, caps, floors)
    triple that Alg 1 expects. `classes` maps each class NAME to the asset
    indices in it; caps/floors map the same names to the weight bounds.
    """
    classes = {name: list(idxs) for name, idxs in spec.class_groups.items()}
    caps = {name: spec.class_guardrails.get(name, (0.0, 1.0))[1] for name in classes}
    floors = {name: spec.class_guardrails.get(name, (0.0, 1.0))[0] for name in classes}
    return classes, caps, floors


def build_qaoa_instance_ksector(n_assets: int,
                                K: Optional[int] = None,
                                lam: float = 1.2,
                                P: "str | float" = "auto",
                                n_days: int = 756,
                                data_seed: int = 42,
                                risk_mode: str = RiskMode.VOLATILITY,
                                penalty_safety: float = 2.0,
                                universe_builder=None,
                                verbose: bool = True):
    """
    Like build_qaoa_instance, but backed by the K-sector engine so it scales far
    past the dense n=20 ceiling (to n=63, the int64 bitstring limit).

    Returns (inst, backend, t_ks, psi_builders) where:
      inst    : a QAOAInstance whose t_xy/t_x are the SECTOR cost tables (length
                C(n,K), not 2^n), and whose s_star/ranked come from the sector.
      backend : a ksector.KSectorBackend for this (n, K).
      t_ks    : the XY-mode sector cost table (== inst.t_xy).
      helpers : dict of sector-native state prep + sampling bound to the backend.

    `universe_builder(n, K)` overrides how the universe is loaded (used by the
    sweep to pass the nested-ladder builder). Defaults to load_universe.
    """
    from portfolio_qaoa import ksector as ks

    K_req = K
    if universe_builder is not None:
        u = universe_builder(n_assets, K_req)
    else:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u = load_universe(n_assets, n_days=n_days, seed=data_seed, K=K_req)

    spec = ObjectiveSpec.from_universe(u, lam=lam, risk_mode=risk_mode)
    n, K = spec.n, spec.K
    classes, caps, floors = _split_guardrails(spec)

    backend = ks.build_backend(n, K)

    # feasible cost spread for P and reporting, on the sector (no 2^n build)
    feas = _feasible_equal_weight_costs(spec)
    spread = float(feas.max() - feas.min()) if len(feas) > 1 else 1.0
    P_val = penalty_safety * spread * K ** 2 if P in ("auto", None) else float(P)

    # SECTOR cost tables -- length C(n,K), never 2^n
    t_ks = spec.equal_weight_cost_table_ksector(backend.states, penalty=P_val)
    # X-mode differs only by the cardinality penalty, which is 0 on the sector,
    # so on the sector t_x == t_xy. Keep both names for interface parity.
    t_xy = t_ks
    t_x = t_ks

    # equal-weight optimum, found on the sector directly
    best_i = int(np.argmin(t_ks))
    s_star = int(backend.states[best_i])
    order = np.argsort(t_ks)
    ranked = [(float(t_ks[i]), tuple(_bits_to_idx(int(backend.states[i]), n)))
              for i in order]

    inst = QAOAInstance(
        spec=spec, universe=u, n=n, K=K, lam=lam, P=P_val,
        names=list(spec.tickers), mu=spec.mu, Sigma=spec.Sigma,
        sigma=np.sqrt(np.diag(spec.Sigma)),
        classes=classes, caps=caps, floors=floors,
        t_xy=t_xy, t_x=t_x, s_star=s_star, ranked=ranked,
        feasible_spread=spread,
    )

    helpers = {
        "warm_dicke": lambda c: ks.warm_dicke_ks(backend, c),
        "uniform_dicke": lambda: ks.uniform_dicke_ks(backend),
        "sample": lambda psi, M, rng: ks.sample_ks(backend, psi, M, rng),
        "run_circuit": lambda theta, psi0, p: backend.run_circuit(theta, psi0, t_ks, p),
        "energy": lambda theta, psi0, p: backend.energy(theta, psi0, t_ks, p),
    }

    if verbose:
        print(f"[K-sector] n={n} K={K}  sector dim C(n,K)={backend.dim:,} "
              f"(dense 2^n would be {2**n:,})")
        print(inst.summary())
        print(f"  P = {P_val:.2f}, spread = {spread:.4f}")

    return inst, backend, t_ks, helpers


def build_qaoa_instance(n_assets: int = 16,
                        K: Optional[int] = None,
                        lam: float = 1.2,
                        P: Optional[str | float] = "auto",
                        n_days: int = 756,
                        data_seed: int = 42,
                        risk_mode: str = RiskMode.VOLATILITY,
                        penalty_safety: float = 2.0,
                        verbose: bool = True,
                        universe: Optional[dict] = None) -> QAOAInstance:
    """
    Load a universe and build the shared instance for the quantum pipeline.

    P="auto" (default) sets the guardrail penalty from the measured cost spread:
    P = penalty_safety * spread * K^2. Pass a float to pin it.

    Dense-statevector cost: this builds the full 2^n cost table, so n <= 20 is
    the practical ceiling (n=16 -> 65,536 entries, fine; n=25 -> 33.5M, do NOT).
    The classical side handles the larger universes; the quantum simulator does
    not, and that is a property of statevector simulation, not of this adapter.

    universe : an already-built load_universe()-schema dict (e.g. from
        data.universe_loader.load_universe_from_csv) to use instead of a
        registry lookup. When given, n_assets/n_days/data_seed/K are ALL
        ignored for loading purposes -- the universe dict's own u["K"]
        (already resolved by whoever built it, e.g. load_universe_from_csv's
        own K argument) is authoritative, exactly mirroring how the registry
        path already bakes K into u["K"] via load_universe() before this
        function ever sees it. Passing a different `K` alongside `universe`
        has no effect; resolve K when building `universe`, not here. This
        lets callers such as the Streamlit CSV-upload path reuse this exact
        function rather than a separate implementation.
    """
    n_check = universe["n_assets"] if universe is not None else n_assets
    if n_check > 20:
        raise ValueError(
            f"n={n_check} needs a 2^{n_check} dense statevector "
            f"({2**n_check:,} amplitudes). The quantum simulator tops out near "
            f"n=20; use n=8 or n=16 for the head-to-head, and compare the "
            f"classical baseline alone at larger n.")

    u = universe if universe is not None else load_universe(n_assets, n_days=n_days, seed=data_seed, K=K)
    spec = ObjectiveSpec.from_universe(u, lam=lam, risk_mode=risk_mode)
    n, K = spec.n, spec.K

    classes, caps, floors = _split_guardrails(spec)

    # Feasible cost spread drives both P and the phase-table scaling report.
    feas_costs = _feasible_equal_weight_costs(spec)
    spread = float(feas_costs.max() - feas_costs.min())

    if P == "auto" or P is None:
        P_val = penalty_safety * spread * K ** 2
    else:
        P_val = float(P)

    # THE shared objective. xy_mode deletes the cardinality penalty (the mixer
    # conserves Hamming weight); the X-mode table keeps it for the baseline rows.
    t_xy = spec.equal_weight_cost_table(xy_mode=True, penalty=P_val)
    t_x = spec.equal_weight_cost_table(xy_mode=False, penalty=P_val)

    ranked, s_star = _brute_force(spec, P_val)

    inst = QAOAInstance(
        spec=spec, universe=u, n=n, K=K, lam=lam, P=P_val,
        names=list(spec.tickers), mu=spec.mu, Sigma=spec.Sigma,
        sigma=np.sqrt(np.diag(spec.Sigma)),
        classes=classes, caps=caps, floors=floors,
        t_xy=t_xy, t_x=t_x, s_star=s_star, ranked=ranked,
        feasible_spread=spread,
    )

    if verbose:
        print(inst.summary())
        print(f"  guardrail penalty P = {P_val:.2f}"
              + ("  (auto: 2*spread*K^2)" if P in ("auto", None) else "  (pinned)"))
        print(f"  one asset over a class cap costs P*(1/K)^2 = {P_val/K**2:.4f}, "
              f"vs feasible spread {spread:.4f}")
        runner = ranked[1][0] - ranked[0][0]
        print(f"  runner-up gap {runner:.6f} ({runner/spread:.2%} of spread)")

    return inst


def _feasible_equal_weight_costs(spec: ObjectiveSpec) -> np.ndarray:
    """Equal-weight costs of every count-feasible K-subset (no penalty term)."""
    import itertools
    base = spec.with_(penalty=0.0)
    out = []
    for combo in itertools.combinations(range(spec.n), spec.K):
        if spec.feasible_subset(combo):
            out.append(base.cost(base.equal_weights(combo)))
    return np.array(out) if out else np.array([0.0, 1.0])


def _brute_force(spec: ObjectiveSpec, P: float):
    """
    Equal-weight ground truth over ALL K-subsets, using the penalised cost so
    the ranking matches what the cost table encodes (infeasible subsets carry
    their penalty rather than being dropped). Returns (ranked, s_star).

    This is the equal-weight optimum the QAOA is trying to concentrate on. It is
    NOT the bilevel optimum — that comes from the classical allocator, and the
    two can differ. The difference is exactly the equal-weight vs weight-
    optimised gap, and it is why the final comparison routes the quantum subset
    through `classical.compare`.
    """
    import itertools
    penalised = spec.with_(penalty=P)
    ranked = []
    for combo in itertools.combinations(range(spec.n), spec.K):
        w = penalised.equal_weights(combo)
        c = penalised.cost(w)
        # add guardrail penalty explicitly (cost() itself does not penalise)
        for name, idxs in spec.class_groups.items():
            wg = w[idxs].sum()
            lo, hi = spec.class_guardrails.get(name, (0.0, 1.0))
            c += P * max(0.0, wg - hi) ** 2 + P * max(0.0, lo - wg) ** 2
        ranked.append((c, combo))
    ranked.sort(key=lambda x: x[0])
    return ranked, _idx_to_bits(ranked[0][1])


# ── handoff to the classical benchmark ──────────────────────────────────────

def optimise_weights(inst: QAOAInstance, subset) -> dict:
    """
    Run the classical inner solve on a fixed subset: the continuous
    weight-optimisation step of the bilevel problem.

    This is the last mile of the pipeline. The quantum layer selected the K
    assets; this returns their optimal weights and the resulting portfolio cost,
    using the SAME allocator every classical benchmark method uses. Given a
    fixed selection, this is a convex problem (SOCP in the volatility form, QP
    in the variance form) that CLARABEL dispatches in ~1.5 ms.

    Returns a dict with status, optimised cost, the weight vector, and the
    equal-weight cost for comparison (so the value of reweighting is visible).
    """
    from portfolio.allocator import Allocator

    subset = sorted(int(i) for i in subset)
    alloc = getattr(inst, "_alloc", None)
    if alloc is None:
        alloc = Allocator(inst.spec)
        object.__setattr__(inst, "_alloc", alloc)  # cache on the instance

    a = alloc.solve(subset)
    eq_cost = float(inst.spec.cost(inst.spec.equal_weights(subset)))
    out = {
        "status": a.status,
        "equal_weight_cost": eq_cost,
        "optimised_cost": float(a.cost) if a.ok else float("inf"),
        "reweighting_gain": (eq_cost - float(a.cost)) if a.ok else float("nan"),
        "weights": ({inst.names[i]: float(a.weights[i]) for i in subset}
                    if a.ok else None),
        "sharpe": float(inst.spec.sharpe(a.weights)) if a.ok else float("nan"),
        "volatility": float(inst.spec.portfolio_vol(a.weights)) if a.ok else float("nan"),
        "expected_return": float(inst.spec.portfolio_return(a.weights)) if a.ok else float("nan"),
    }
    return out


def rerank_candidates(inst: QAOAInstance, candidates) -> list:
    """
    Re-rank quantum-surfaced candidate subsets by their OPTIMISED cost.

    `candidates` is the output of readout.top_m_subsets: (s, eq_cost, prob,
    shots). The quantum layer ordered them by equal-weight cost, a surrogate;
    this re-solves weights for each and reorders by the true objective. The
    winner is the first entry. Returns a list of dicts, best optimised cost
    first.
    """
    from portfolio.allocator import Allocator

    alloc = getattr(inst, "_alloc", None)
    if alloc is None:
        alloc = Allocator(inst.spec)
        object.__setattr__(inst, "_alloc", alloc)

    out = []
    for s, eq_cost, prob, shots in candidates:
        subset = sorted(_bits_to_idx(int(s), inst.n))
        a = alloc.solve(subset)
        out.append({
            "s": int(s),
            "subset": subset,
            "tickers": [inst.names[i] for i in subset],
            "equal_weight_cost": float(eq_cost),
            "optimised_cost": float(a.cost) if a.ok else float("inf"),
            "status": a.status,
            "probability": float(prob),
            "shots_seen": int(shots),
        })
    out.sort(key=lambda d: d["optimised_cost"])
    return out


def emit_quantum_result(inst: QAOAInstance, s_star: int, metrics: dict,
                        method: str, path: str | Path,
                        train_evals: int = 0, wall_clock: float = 0.0,
                        candidates=None) -> dict:
    """
    Write the JSON that `classical.compare --quantum-result` consumes.

    The subset is what the QAOA selected. `compare.py` re-scores it through the
    SAME allocator every classical method uses, so the quantum row is weight-
    allocated and directly comparable — not left at equal weight.

    Now also runs the inner weight solve here, so the JSON carries the FINAL
    optimised portfolio (weights, optimised cost), not just the subset and its
    equal-weight cost. If `candidates` (from readout.top_m_subsets) is passed,
    the emitted subset is the one with the best OPTIMISED cost among them,
    rather than the single equal-weight best — closing the surrogate gap.
    """
    # Optionally upgrade the selection: re-rank quantum candidates by optimised
    # cost and take the true winner.
    reranked = None
    if candidates:
        reranked = rerank_candidates(inst, candidates)
        if reranked and reranked[0]["status"] == "optimal":
            best = reranked[0]
            s_star = _idx_to_bits(best["subset"])

    subset = sorted(_bits_to_idx(s_star, inst.n))
    weighted = optimise_weights(inst, subset)

    payload = {
        "method": method,
        "universe_n": inst.n,
        "K": inst.K,
        "lambda": inst.lam,
        "subset": subset,
        "subset_tickers": [inst.names[i] for i in subset],
        # both costs, so the value of the classical weight layer is explicit
        "equal_weight_cost": weighted["equal_weight_cost"],
        "optimised_cost": weighted["optimised_cost"],
        "reweighting_gain": weighted["reweighting_gain"],
        "optimised_weights": weighted["weights"],
        "sharpe": weighted["sharpe"],
        "volatility": weighted["volatility"],
        "expected_return": weighted["expected_return"],
        "allocator_status": weighted["status"],
        "inner_solves": int(train_evals),
        "circuit_evals": int(metrics.get("circuit_evals", train_evals)),
        "wall_clock": float(wall_clock),
        "p_optimum_equalweight": float(metrics.get("p_optimum", float("nan"))),
        "p_feasible": float(metrics.get("p_feasible", float("nan"))),
        "p_exactly_K": float(metrics.get("p_exactly_K", float("nan"))),
        "shots_99": (None if metrics.get("shots_99") in (float("inf"), None)
                     else int(metrics.get("shots_99"))),
    }
    if reranked is not None:
        payload["candidate_reranking"] = reranked
        payload["selection_upgraded_by_reranking"] = (
            reranked[0]["s"] != candidates[0][0] if candidates else False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


__all__ = ["QAOAInstance", "build_qaoa_instance", "build_qaoa_instance_ksector",
           "emit_quantum_result", "optimise_weights", "rerank_candidates"]
