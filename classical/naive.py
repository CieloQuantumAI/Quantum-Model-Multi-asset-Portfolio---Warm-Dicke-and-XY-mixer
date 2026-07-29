"""
classical/naive.py
==================
Tier 1 — the baselines that cost nothing and are surprisingly hard to beat.

Include 1/N deliberately and do not treat it as a throwaway. DeMiguel, Garlappi
and Uppal (2009), "Optimal Versus Naive Diversification", showed that naive
equal weighting beats most optimised policies out of sample once estimation
error in mu is accounted for. If a sophisticated pipeline cannot beat 1/N on a
walk-forward test, that is the finding and it must be reported as such.

These are reference points, not competitors. Several of them ignore the
cardinality constraint on purpose, which is why each carries an explicit
`respects_cardinality` flag — comparing a K-constrained method against an
unconstrained one without saying so is how benchmarks mislead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from portfolio.allocator import Allocator
from portfolio.objective import ObjectiveSpec, RiskMode


@dataclass
class NaiveResult:
    method: str
    weights: np.ndarray
    cost: float
    respects_cardinality: bool
    respects_guardrails: bool
    notes: str = ""


def _wrap(spec: ObjectiveSpec, w: np.ndarray, name: str, notes: str = "") -> NaiveResult:
    held = int((w > 1e-6).sum())
    viol = spec.check_weights(w)
    guard_ok = not spec.guardrail_violation(w)
    return NaiveResult(name, w, spec.cost(w), held == spec.K, guard_ok,
                       notes + ("" if not viol else f" | violations: {len(viol)}"))


def one_over_n(spec: ObjectiveSpec) -> NaiveResult:
    """Equal weight across the whole universe. No cardinality constraint."""
    w = np.ones(spec.n) / spec.n
    return _wrap(spec, w, "1/N (all assets)", "ignores cardinality by design")


def one_over_k(spec: ObjectiveSpec, subset: Sequence[int]) -> NaiveResult:
    """
    Equal weight on a given subset — normally the exact optimum's subset.
    Isolates how much the WEIGHT layer is worth, holding selection fixed.
    """
    w = spec.equal_weights(subset)
    return _wrap(spec, w, "1/K on optimal subset",
                 "isolates the value of weight optimisation")


def sixty_forty(spec: ObjectiveSpec,
                equity_ticker: str = "VOO",
                bond_ticker: str = "BND") -> Optional[NaiveResult]:
    """The industry default: 60% broad equity, 40% broad bonds."""
    try:
        ie = spec.tickers.index(equity_ticker)
        ib = spec.tickers.index(bond_ticker)
    except ValueError:
        return None
    w = np.zeros(spec.n)
    w[ie], w[ib] = 0.60, 0.40
    return _wrap(spec, w, f"60/40 ({equity_ticker}/{bond_ticker})",
                 "two assets only")


def unconstrained_optimum(spec: ObjectiveSpec,
                          enforce_guardrails: bool = True) -> NaiveResult:
    """
    Best continuous portfolio with NO cardinality limit. This is the upper bound
    on performance — the gap to it is the price of holding only K assets.
    """
    import cvxpy as cp
    w = cp.Variable(spec.n)
    L = np.linalg.cholesky(spec.Sigma + 1e-12 * np.eye(spec.n)).T
    risk = (cp.norm(L @ w, 2) if spec.risk_mode == RiskMode.VOLATILITY
            else cp.sum_squares(L @ w))
    cons = [cp.sum(w) == 1, w >= 0, w <= spec.weight_bounds_hi]
    if enforce_guardrails:
        for j, c in enumerate(spec.class_names):
            lo, hi = spec.class_guardrails.get(c, (0.0, 1.0))
            cons += [spec.class_matrix[j] @ w <= hi, spec.class_matrix[j] @ w >= lo]
    cp.Problem(cp.Minimize(-spec.mu @ w + spec.lam * risk), cons).solve(solver="CLARABEL")
    wv = np.clip(np.asarray(w.value, dtype=float), 0, None)
    return _wrap(spec, wv, "Unconstrained (no cardinality)",
                 "upper bound; cardinality not enforced")


def min_variance(spec: ObjectiveSpec) -> NaiveResult:
    """Global minimum variance, long only. Ignores mu entirely."""
    import cvxpy as cp
    w = cp.Variable(spec.n)
    L = np.linalg.cholesky(spec.Sigma + 1e-12 * np.eye(spec.n)).T
    cp.Problem(cp.Minimize(cp.sum_squares(L @ w)),
               [cp.sum(w) == 1, w >= 0, w <= spec.weight_bounds_hi]).solve(solver="CLARABEL")
    wv = np.clip(np.asarray(w.value, dtype=float), 0, None)
    return _wrap(spec, wv, "Min variance", "ignores expected returns")


def random_feasible_baseline(spec: ObjectiveSpec, alloc: Allocator,
                             n_draws: int = 200, seed: int = 5) -> NaiveResult:
    """
    Best of n random feasible subsets, properly weighted. The "monkey score":
    any method must beat this by a wide margin to have earned anything.
    """
    rng = np.random.default_rng(seed)
    best, best_c = None, np.inf
    drawn = 0
    while drawn < n_draws:
        c = tuple(sorted(rng.choice(spec.n, spec.K, replace=False).tolist()))
        if not spec.feasible_subset(c):
            continue
        drawn += 1
        a = alloc.solve(c)
        if a.ok and a.cost < best_c:
            best, best_c = a.weights, a.cost
    return _wrap(spec, best, f"Best of {n_draws} random subsets",
                 "the monkey score")


def all_naive(spec: ObjectiveSpec, alloc: Allocator,
              optimal_subset: Optional[Sequence[int]] = None) -> List[NaiveResult]:
    out = [one_over_n(spec)]
    if optimal_subset is not None:
        out.append(one_over_k(spec, optimal_subset))
    sf = sixty_forty(spec)
    if sf is not None:
        out.append(sf)
    out.append(min_variance(spec))
    out.append(unconstrained_optimum(spec))
    out.append(random_feasible_baseline(spec, alloc))
    return out


__all__ = ["NaiveResult", "one_over_n", "one_over_k", "sixty_forty",
           "unconstrained_optimum", "min_variance", "random_feasible_baseline",
           "all_naive"]
