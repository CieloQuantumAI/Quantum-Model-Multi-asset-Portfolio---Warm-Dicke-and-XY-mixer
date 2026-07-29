"""
classical/heuristics.py
=======================
Tier 2 — the methods QAOA is actually competing against.

Brute force is the ground truth, not the competitor. The honest comparison for a
quantum heuristic is against other heuristics given a COMPARABLE BUDGET. The
model spec's default training run is 600 Nelder-Mead iterations x 16 restarts =
9,600 energy evaluations; give simulated annealing and multi-start local search
the same number of inner solves and report what each achieves.

Comparing a method with 9,600 evaluations against a greedy pass with 50 is not a
benchmark.

Budget accounting
-----------------
Every method takes a `Budget` and stops when it is exhausted. The shared unit is
the inner solve, because that is the dominant cost for all of them and it is the
only unit that transfers across methods. Wall clock is reported alongside but is
machine-dependent.

Each method returns a HeuristicResult with the subset, weights, cost, the number
of inner solves consumed, and the best-so-far trace for convergence plots.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from portfolio.allocator import Allocator
from portfolio.objective import ObjectiveSpec


class BudgetExhausted(Exception):
    pass


@dataclass
class Budget:
    """Shared work counter. `max_solves=None` means unlimited."""
    max_solves: Optional[int] = None
    used: int = 0

    def spend(self, k: int = 1):
        self.used += k
        if self.max_solves is not None and self.used > self.max_solves:
            raise BudgetExhausted
    @property
    def remaining(self) -> Optional[int]:
        return None if self.max_solves is None else max(0, self.max_solves - self.used)


@dataclass
class HeuristicResult:
    method: str
    subset: Optional[Tuple[int, ...]]
    weights: Optional[np.ndarray]
    cost: float
    inner_solves: int
    wall_clock: float
    trace: List[float] = field(default_factory=list)
    restarts: int = 1
    notes: str = ""


class _Evaluator:
    """Wraps the allocator so every evaluation is metered against a Budget."""

    def __init__(self, alloc: Allocator, budget: Budget):
        self.alloc = alloc
        self.budget = budget
        self.best_cost = np.inf
        self.best = None
        self.trace: List[float] = []

    def __call__(self, subset: Sequence[int]) -> float:
        key = tuple(sorted(int(i) for i in subset))
        a = self.alloc.solve(key)
        # Charge EVERY evaluation, cached or not. Memoisation is an
        # implementation detail; the budget measures how many candidate
        # portfolios the method examined, which is the unit that transfers to
        # the quantum side (energy evaluations). Not charging cache hits also
        # lets a converged local search spin forever without spending budget.
        self.budget.spend()
        if a.ok and a.cost < self.best_cost:
            self.best_cost, self.best = a.cost, a
        self.trace.append(self.best_cost)
        return a.cost


def _finish(name: str, ev: _Evaluator, t0: float, restarts: int = 1,
            notes: str = "") -> HeuristicResult:
    b = ev.best
    return HeuristicResult(
        method=name,
        subset=b.subset if b else None,
        weights=b.weights if b else None,
        cost=ev.best_cost,
        inner_solves=ev.budget.used,
        wall_clock=time.perf_counter() - t0,
        trace=ev.trace,
        restarts=restarts,
        notes=notes,
    )


def _random_feasible(spec: ObjectiveSpec, rng: np.random.Generator,
                     tries: int = 5000) -> Optional[Tuple[int, ...]]:
    """Uniform-ish draw from guardrail-feasible subsets by rejection."""
    for _ in range(tries):
        c = tuple(sorted(rng.choice(spec.n, spec.K, replace=False).tolist()))
        if spec.feasible_subset(c):
            return c
    return None


# ── 1. greedy forward selection ─────────────────────────────────────────────

def greedy_forward(spec: ObjectiveSpec, alloc: Allocator,
                   budget: Optional[Budget] = None) -> HeuristicResult:
    """
    Grow from the empty set, adding whichever asset most improves the inner
    solve. Intermediate sets of size < K are evaluated with the same allocator,
    which is why partial portfolios are allowed to skip the cardinality check.
    """
    budget = budget or Budget()
    ev = _Evaluator(alloc, budget)
    t0 = time.perf_counter()
    chosen: List[int] = []
    try:
        while len(chosen) < spec.K:
            best_i, best_c = None, np.inf
            for i in range(spec.n):
                if i in chosen:
                    continue
                cand = chosen + [i]
                c = ev(cand) if len(cand) == spec.K else _partial_cost(spec, alloc, cand, budget)
                if c < best_c:
                    best_i, best_c = i, c
            if best_i is None:
                break
            chosen.append(best_i)
    except BudgetExhausted:
        pass
    # the final full-size set must be scored properly and be feasible
    if len(chosen) == spec.K:
        try:
            ev(chosen)
        except BudgetExhausted:
            pass
    return _finish("greedy_forward", ev, t0,
                   notes="" if ev.best else "no feasible set reached")


_PARTIAL_CACHE: dict[int, Allocator] = {}


def _partial_allocator(spec: ObjectiveSpec) -> Allocator:
    """
    Allocator for sets whose size is not K.

    Per-asset caps and class guardrails were written for K-asset portfolios. A
    single-asset set must put w = 1 on that asset, which breaches its cap, so a
    strict allocator returns `infeasible` for every size-1 set and greedy
    forward selection can never get started. Relax bounds and guardrails for the
    intermediate steps; the final size-K set is always scored by the real
    allocator.
    """
    key = id(spec)
    if key not in _PARTIAL_CACHE:
        relaxed = spec.with_(
            weight_bounds_lo=np.zeros(spec.n),
            weight_bounds_hi=np.ones(spec.n),
        )
        _PARTIAL_CACHE[key] = Allocator(relaxed, enforce_guardrails=False)
    return _PARTIAL_CACHE[key]


def _partial_cost(spec: ObjectiveSpec, alloc: Allocator,
                  subset: Sequence[int], budget: Budget) -> float:
    """Cost of a set whose size is not K, with bounds and guardrails relaxed."""
    a = _partial_allocator(spec).solve(tuple(sorted(int(i) for i in subset)))
    budget.spend()
    return a.cost


# ── 2. greedy backward elimination ──────────────────────────────────────────

def greedy_backward(spec: ObjectiveSpec, alloc: Allocator,
                    budget: Optional[Budget] = None) -> HeuristicResult:
    """Start from all n assets and drop the least useful until K remain."""
    budget = budget or Budget()
    ev = _Evaluator(alloc, budget)
    t0 = time.perf_counter()
    current = list(range(spec.n))
    try:
        while len(current) > spec.K:
            best_drop, best_c = None, np.inf
            for i in current:
                cand = [j for j in current if j != i]
                c = (ev(cand) if len(cand) == spec.K
                     else _partial_cost(spec, alloc, cand, budget))
                if c < best_c:
                    best_drop, best_c = i, c
            if best_drop is None:
                break
            current.remove(best_drop)
    except BudgetExhausted:
        pass
    if len(current) == spec.K:
        try:
            ev(current)
        except BudgetExhausted:
            pass
    return _finish("greedy_backward", ev, t0)


# ── 3. two-swap local search, multi-start ───────────────────────────────────

def two_swap_neighbours(spec: ObjectiveSpec, subset: Sequence[int]):
    """Every feasible one-in-one-out neighbour. This is Algorithm 11's polish."""
    inside = list(subset)
    outside = [i for i in range(spec.n) if i not in set(inside)]
    for a in inside:
        for b in outside:
            # No count-based filter here. Count feasibility is exact only under
            # equal weighting; the allocator returns +inf for anything genuinely
            # infeasible, so filtering here would prune real candidates.
            yield tuple(sorted([i for i in inside if i != a] + [b]))


def two_swap_local_search(spec: ObjectiveSpec, alloc: Allocator,
                          budget: Optional[Budget] = None,
                          restarts: int = 16, seed: int = 5,
                          start: Optional[Sequence[int]] = None,
                          first_improvement: bool = False) -> HeuristicResult:
    """
    Steepest-descent 2-swap to a local optimum, repeated from random feasible
    starts until the budget runs out.

    This is the closest classical analogue of the QAOA readout plus polish, and
    on a landscape whose top three portfolios are single swaps apart it is a
    strong competitor. Do not weaken it.
    """
    budget = budget or Budget()
    ev = _Evaluator(alloc, budget)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_restart = 0
    try:
        while n_restart < restarts:
            cur = (tuple(sorted(start)) if (start is not None and n_restart == 0)
                   else _random_feasible(spec, rng))
            if cur is None:
                break
            n_restart += 1
            cur_c = ev(cur)
            improved = True
            while improved:
                improved = False
                best_n, best_c = None, cur_c
                for cand in two_swap_neighbours(spec, cur):
                    c = ev(cand)
                    if c < best_c - 1e-15:
                        best_n, best_c = cand, c
                        if first_improvement:
                            break
                if best_n is not None:
                    cur, cur_c, improved = best_n, best_c, True
    except BudgetExhausted:
        pass
    return _finish("two_swap_local_search", ev, t0, restarts=n_restart)


# ── 4. simulated annealing ──────────────────────────────────────────────────

def simulated_annealing(spec: ObjectiveSpec, alloc: Allocator,
                        budget: Optional[Budget] = None,
                        seed: int = 5, t_start: Optional[float] = None,
                        t_end_frac: float = 1e-3,
                        restarts: int = 1) -> HeuristicResult:
    """
    Metropolis over subsets with the 2-swap neighbourhood.

    The initial temperature is calibrated from the observed cost scale rather
    than hardcoded, because the cost spread on this data (~0.078) is nothing
    like a generic combinatorial objective. Without that calibration SA either
    accepts everything or nothing, which is the usual way an SA baseline gets
    accidentally crippled.
    """
    budget = budget or Budget(max_solves=9600)
    ev = _Evaluator(alloc, budget)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # calibrate temperature from a short random walk
    probe = []
    try:
        cur = _random_feasible(spec, rng)
        c_cur = ev(cur)
        for cand in itertools.islice(two_swap_neighbours(spec, cur), 40):
            probe.append(abs(ev(cand) - c_cur))
    except BudgetExhausted:
        return _finish("simulated_annealing", ev, t0)
    scale = float(np.median([p for p in probe if np.isfinite(p)] or [1e-3]))
    T0 = t_start if t_start is not None else max(scale, 1e-9)
    T1 = T0 * t_end_frac
    total = budget.max_solves or 9600
    n_restart = 0

    try:
        while n_restart < restarts:
            n_restart += 1
            cur = _random_feasible(spec, rng)
            c_cur = ev(cur)
            while True:
                frac = min(1.0, budget.used / max(total, 1))
                T = T0 * (T1 / T0) ** frac                  # geometric cooling
                neigh = list(itertools.islice(
                    two_swap_neighbours(spec, cur), None))
                if not neigh:
                    break
                cand = neigh[rng.integers(len(neigh))]
                c_new = ev(cand)
                if not np.isfinite(c_new):
                    continue
                d = c_new - c_cur
                if d <= 0 or rng.random() < np.exp(-d / max(T, 1e-15)):
                    cur, c_cur = cand, c_new
    except BudgetExhausted:
        pass
    return _finish("simulated_annealing", ev, t0, restarts=n_restart,
                   notes=f"T0={T0:.2e}")


# ── 5. relaxation + rounding (the classical analogue of WarmQP) ─────────────

def relax_and_round(spec: ObjectiveSpec, alloc: Allocator,
                    budget: Optional[Budget] = None,
                    n_candidates: int = 32, seed: int = 5) -> HeuristicResult:
    """
    Solve the cardinality-relaxed problem over all n assets, then take the
    top-K by weight and repair to feasibility. Additional candidates come from
    perturbing the relaxed solution.

    This is the most informative single comparison in the suite: it is the
    classical version of the spec's WarmQP prior, so it isolates how much the
    quantum layer adds over simply rounding a convex relaxation.
    """
    import cvxpy as cp

    budget = budget or Budget()
    ev = _Evaluator(alloc, budget)
    t0 = time.perf_counter()

    w = cp.Variable(spec.n)
    L = np.linalg.cholesky(spec.Sigma + 1e-12 * np.eye(spec.n)).T
    risk = (cp.norm(L @ w, 2) if spec.risk_mode == "volatility"
            else cp.sum_squares(L @ w))
    cons = [cp.sum(w) == 1, w >= 0, w <= spec.weight_bounds_hi]
    for j, c in enumerate(spec.class_names):
        lo, hi = spec.class_guardrails.get(c, (0.0, 1.0))
        cons += [spec.class_matrix[j] @ w <= hi, spec.class_matrix[j] @ w >= lo]
    try:
        cp.Problem(cp.Minimize(-spec.mu @ w + spec.lam * risk), cons).solve(solver="CLARABEL")
        wr = np.asarray(w.value, dtype=float)
    except Exception:
        return _finish("relax_and_round", ev, t0, notes="relaxation failed")

    rng = np.random.default_rng(seed)
    try:
        base = tuple(sorted(np.argsort(-wr)[:spec.K].tolist()))
        if spec.feasible_subset(base):
            ev(base)
        for _ in range(n_candidates):
            noise = wr * (1.0 + 0.35 * rng.standard_normal(spec.n))
            cand = tuple(sorted(np.argsort(-noise)[:spec.K].tolist()))
            if spec.feasible_subset(cand):
                ev(cand)
    except BudgetExhausted:
        pass
    return _finish("relax_and_round", ev, t0,
                   notes="relaxed weights rounded to top-K")


ALL_HEURISTICS: dict[str, Callable] = {
    "greedy_forward": greedy_forward,
    "greedy_backward": greedy_backward,
    "two_swap_local_search": two_swap_local_search,
    "simulated_annealing": simulated_annealing,
    "relax_and_round": relax_and_round,
}

__all__ = ["Budget", "BudgetExhausted", "HeuristicResult", "greedy_forward",
           "greedy_backward", "two_swap_local_search", "simulated_annealing",
           "relax_and_round", "two_swap_neighbours", "ALL_HEURISTICS"]
