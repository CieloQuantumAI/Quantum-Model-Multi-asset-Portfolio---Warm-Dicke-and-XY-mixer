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

        prob = cp.Problem(cp.Minimize(-mu_p @ w + spec.lam * risk), cons)
        return dict(prob=prob, w=w, mu=mu_p, L=L_p, lo=lo_p, hi=hi_p,
                    C=C_p, cl_lo=cl_lo, cl_hi=cl_hi)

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
