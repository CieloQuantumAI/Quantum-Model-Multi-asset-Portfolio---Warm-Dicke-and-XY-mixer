"""
portfolio/allocator.py
======================
The inner layer of the bilevel problem: given a subset of K assets, find the
optimal weights on that subset.

    min over subsets S, |S| = K:  [ min over weights w on S:  cost(w) ]
                                   ^^^^^^^^^^^^^^^^^^^^^^^^ this module

Convex in both risk modes: a QP for RiskMode.VARIANCE, an SOCP for
RiskMode.VOLATILITY. Solved with cvxpy + CLARABEL.

Three things this module does that the original notebook did not
-----------------------------------------------------------------
1. Class guardrails are enforced INSIDE the inner solve. The notebook applied
   them to the continuous problem but omitted them from the cardinality search,
   so its baseline was solving a less constrained problem than the model it was
   benchmarking.
2. Failures are surfaced, not swallowed. `except: continue` hides infeasible
   subsets and makes the reported optimum unreliable. Every solve returns an
   explicit status and the caller counts them.
3. No post-hoc clipping and renormalisation. The notebook did
   `w = clip(w, lo, hi); w /= w.sum()`, which pushes weights back outside the
   bounds it had just enforced. Here the solver's answer is checked, not patched.

Since the ObjectiveSpec split (transaction costs, diversification, liquidity)
--------------------------------------------------------------------------
The inner solve now optimizes over three more terms, all off by default:
  - liquidity: a HARD constraint (liq @ w >= min_liquidity), same split as
    class guardrails -- pass/fail, not a preference.
  - diversification (div_lambda * sum(w^2)) and an optional hard
    max_concentration cap: unlike the equal-weight QAOA tables, cvxpy is free
    to choose UNEQUAL weights within a subset, so these terms do real work
    here even though div_lambda is a no-op in equal_weight_cost_table.
  - transaction costs (L1 turnover vs. spec.w_prev, restricted to the current
    subset): the cost of assets sold entirely out of the subset is a constant
    given that subset and is picked up via Allocation.cost = spec.cost(w_full)
    (full n-length vectors) rather than inside the cvxpy problem itself.

Performance
-----------
Problems are built once per K with cvxpy Parameters and re-solved, so
canonicalisation is not repeated. Measured ~1.5 ms per solve, i.e. about 19 s
for all 12,870 feasible subsets at n=16.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import cvxpy as cp
    _HAVE_CVXPY = True
except ImportError:                                     # pragma: no cover
    _HAVE_CVXPY = False

from portfolio.objective import ObjectiveSpec, RiskMode

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"
SOLVER_ERROR = "solver_error"


@dataclass
class Allocation:
    subset: Tuple[int, ...]
    weights: Optional[np.ndarray]     # full length-n vector, or None if not solved
    cost: float                       # +inf when not solved
    status: str
    solve_time: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == OPTIMAL


class Allocator:
    """
    Cached convex allocator.

    allocator = Allocator(spec)
    a = allocator.solve([0, 3, 5, 7, 9, 11, 13, 15])
    if a.ok: ...

    `n_solves` counts every inner solve performed. It is the shared unit of work
    for comparing methods at equal budget, so do not reset it mid-comparison.
    """

    def __init__(self, spec: ObjectiveSpec, solver: str = "CLARABEL",
                 enforce_guardrails: bool = True, verbose: bool = False):
        if not _HAVE_CVXPY:
            raise ImportError("cvxpy is required: pip install cvxpy")
        self.spec = spec
        self.solver = solver
        self.enforce_guardrails = enforce_guardrails
        self.verbose = verbose
        self.n_solves = 0
        self.status_counts: Dict[str, int] = {OPTIMAL: 0, INFEASIBLE: 0, SOLVER_ERROR: 0}
        self._cache: Dict[int, dict] = {}
        self._memo: Dict[Tuple[int, ...], Allocation] = {}

    # ── problem construction ────────────────────────────────────────────────

    def _build(self, K: int) -> dict:
        spec = self.spec
        n_cls = len(spec.class_names)
        w = cp.Variable(K, name="w")
        mu_p = cp.Parameter(K, name="mu")
        L_p = cp.Parameter((K, K), name="L")            # Cholesky factor of Sigma_sub
        lo_p = cp.Parameter(K, name="lo")
        hi_p = cp.Parameter(K, name="hi")
        C_p = cp.Parameter((n_cls, K), name="C")        # class membership on the subset
        cl_lo = cp.Parameter(n_cls, name="cl_lo")
        cl_hi = cp.Parameter(n_cls, name="cl_hi")

        risk = (cp.norm(L_p @ w, 2) if spec.risk_mode == RiskMode.VOLATILITY
                else cp.sum_squares(L_p @ w))
        cons = [cp.sum(w) == 1, w >= lo_p, w <= hi_p]
        if self.enforce_guardrails and n_cls:
            cons += [C_p @ w <= cl_hi, C_p @ w >= cl_lo]

        objective = -mu_p @ w + spec.lam * risk

        # Diversification: same anti-concentration regulariser as
        # ObjectiveSpec.diversification_cost, but here it is NOT a constant --
        # cvxpy is free to choose unequal weights within the subset, so this
        # term does real work (pulling away from a corner solution where one
        # asset sits at its per-asset cap).
        if spec.div_lambda != 0.0:
            objective = objective + spec.div_lambda * cp.sum_squares(w)

        # Optional hard cap on concentration, distinct from the soft
        # div_lambda regulariser above -- a genuine pass/fail limit, like a
        # guardrail, rather than a preference.
        if spec.max_concentration is not None:
            cons += [cp.sum_squares(w) <= spec.max_concentration]

        # Liquidity: hard floor on weighted-average liquidity, same split as
        # class guardrails (hard constraint here; soft penalty in
        # ObjectiveSpec.liquidity_penalty for the QAOA-facing tables).
        liq_p = None
        if spec.liquidity is not None and spec.min_liquidity > 0:
            liq_p = cp.Parameter(K, name="liq")
            cons += [liq_p @ w >= spec.min_liquidity]

        # Transaction cost: L1 turnover vs. the previously-held weights,
        # restricted to this subset. Assets held in w_prev but excluded from
        # this subset entirely (sold to zero) are NOT in this term -- their
        # cost is a constant given the subset (see ObjectiveSpec.
        # transaction_cost's docstring) and is correctly picked up when
        # Allocation.cost is computed via spec.cost(w_full) below, using the
        # FULL n-length vectors. This term only affects the INNER choice of
        # weights among the assets that ARE in the subset.
        w_prev_p = None
        if spec.w_prev is not None and spec.tx_cost_bps != 0.0:
            w_prev_p = cp.Parameter(K, name="w_prev_sub")
            objective = objective + (spec.tx_cost_bps / 1e4) * 0.5 * cp.norm(w - w_prev_p, 1)

        prob = cp.Problem(cp.Minimize(objective), cons)
        return dict(prob=prob, w=w, mu=mu_p, L=L_p, lo=lo_p, hi=hi_p,
                    C=C_p, cl_lo=cl_lo, cl_hi=cl_hi, liq=liq_p, w_prev_sub=w_prev_p)

    def _cholesky(self, Sg: np.ndarray) -> np.ndarray:
        jitter = 0.0
        for _ in range(6):
            try:
                return np.linalg.cholesky(Sg + jitter * np.eye(len(Sg))).T
            except np.linalg.LinAlgError:
                jitter = max(jitter * 10, 1e-12)
        raise np.linalg.LinAlgError("subset covariance not PSD even with jitter")

    # ── the solve ───────────────────────────────────────────────────────────

    def solve(self, subset: Sequence[int], use_memo: bool = True) -> Allocation:
        spec = self.spec
        key = tuple(sorted(int(i) for i in subset))
        if use_memo and key in self._memo:
            return self._memo[key]

        K = len(key)
        if K not in self._cache:
            self._cache[K] = self._build(K)
        c = self._cache[K]
        idx = list(key)

        t0 = time.perf_counter()
        try:
            c["mu"].value = spec.mu[idx]
            c["L"].value = self._cholesky(spec.Sigma[np.ix_(idx, idx)])
            c["lo"].value = spec.weight_bounds_lo[idx]
            c["hi"].value = spec.weight_bounds_hi[idx]
            if self.enforce_guardrails and len(spec.class_names):
                c["C"].value = spec.class_matrix[:, idx]
                c["cl_lo"].value = np.array(
                    [spec.class_guardrails.get(n_, (0.0, 1.0))[0] for n_ in spec.class_names])
                c["cl_hi"].value = np.array(
                    [spec.class_guardrails.get(n_, (0.0, 1.0))[1] for n_ in spec.class_names])
            if c["liq"] is not None:
                c["liq"].value = spec.liquidity[idx]
            if c["w_prev_sub"] is not None:
                c["w_prev_sub"].value = spec.w_prev[idx]
            c["prob"].solve(solver=self.solver, warm_start=True)
            status, wv = c["prob"].status, c["w"].value
        except Exception as e:                           # solver blew up
            if self.verbose:
                print(f"  solver error on {key}: {e}")
            status, wv = SOLVER_ERROR, None
        dt = time.perf_counter() - t0

        self.n_solves += 1

        if status in ("infeasible", "infeasible_inaccurate"):
            res = Allocation(key, None, np.inf, INFEASIBLE, dt)
        elif status not in ("optimal", "optimal_inaccurate") or wv is None:
            res = Allocation(key, None, np.inf, SOLVER_ERROR, dt)
        else:
            w_full = np.zeros(spec.n)
            # tiny negatives from the solver are numerical, not decisions
            w_sub = np.asarray(wv, dtype=float)
            w_sub[np.abs(w_sub) < 1e-12] = 0.0
            w_full[idx] = w_sub
            res = Allocation(key, w_full, spec.cost(w_full), OPTIMAL, dt)

        self.status_counts[res.status] += 1
        if use_memo:
            self._memo[key] = res
        return res

    def solve_equal_weight(self, subset: Sequence[int]) -> Allocation:
        """Reference point: 1/K weights, no optimisation. May be infeasible."""
        key = tuple(sorted(int(i) for i in subset))
        w = self.spec.equal_weights(key)
        errs = self.spec.check_weights(w, key)
        return Allocation(key, w, self.spec.cost(w),
                          OPTIMAL if not errs else INFEASIBLE, 0.0)

    # ── bookkeeping ─────────────────────────────────────────────────────────

    def reset_counters(self):
        self.n_solves = 0
        self.status_counts = {OPTIMAL: 0, INFEASIBLE: 0, SOLVER_ERROR: 0}

    def report(self) -> str:
        s = self.status_counts
        return (f"{self.n_solves:,} inner solves  "
                f"(optimal {s[OPTIMAL]:,} | infeasible {s[INFEASIBLE]:,} | "
                f"error {s[SOLVER_ERROR]:,})  cached {len(self._memo):,}")


__all__ = ["Allocator", "Allocation", "OPTIMAL", "INFEASIBLE", "SOLVER_ERROR"]
