"""
classical/exact.py
==================
Tier 0 — the ground truth. Every other number in the benchmark is expressed
relative to this one.

Enumerate every guardrail-feasible K-subset, run the inner allocator on each,
take the minimum cost. At n=8 and n=16 this is exhaustive and PROVABLY optimal.

Measured at n=16, K=8: 10,500 feasible subsets, ~19 s, zero solver failures.

Report the wall clock honestly. If exact enumeration returns the provable
optimum in 19 seconds, that is the headline fact about this problem size and the
writeup must say so rather than leaving a reviewer to discover it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from portfolio.allocator import INFEASIBLE, OPTIMAL, SOLVER_ERROR, Allocator
from portfolio.objective import ObjectiveSpec

CACHE_DIR = Path("cache")


@dataclass
class ExactResult:
    best_subset: Tuple[int, ...]
    best_weights: np.ndarray
    best_cost: float
    subsets: List[Tuple[int, ...]]        # feasible subsets, in enumeration order
    costs: np.ndarray                     # aligned with `subsets`, inf where unsolved
    status_counts: Dict[str, int]
    n_enumerated: int
    n_feasible: int
    inner_solves: int
    wall_clock: float
    exhaustive: bool

    def ranking(self) -> np.ndarray:
        """Indices into `subsets`, best first."""
        return np.argsort(self.costs)

    def top(self, k: int = 10) -> List[Tuple[Tuple[int, ...], float]]:
        order = self.ranking()[:k]
        return [(self.subsets[i], float(self.costs[i])) for i in order]

    def rank_of(self, subset: Sequence[int]) -> Optional[int]:
        """1-based rank of a subset among feasible ones, or None if not feasible."""
        key = tuple(sorted(int(i) for i in subset))
        try:
            pos = self.subsets.index(key)
        except ValueError:
            return None
        return int((self.costs < self.costs[pos]).sum()) + 1

    def gap_summary(self) -> dict:
        c = np.sort(self.costs[np.isfinite(self.costs)])
        spread = float(c[-1] - c[0])
        return {
            "best": float(c[0]),
            "runner_up_gap": float(c[1] - c[0]) if len(c) > 1 else float("nan"),
            "gap_pct_of_spread": float((c[1] - c[0]) / spread) if len(c) > 1 and spread else float("nan"),
            "spread": spread,
            "n_within_1pct_of_spread": int((c <= c[0] + 0.01 * spread).sum()),
            "uniform_baseline": 1.0 / len(c),
        }


def _spec_key(spec: ObjectiveSpec, enforce_guardrails: bool) -> str:
    h = hashlib.sha256()
    for a in (spec.mu, spec.Sigma, spec.weight_bounds_lo, spec.weight_bounds_hi):
        h.update(np.ascontiguousarray(a, dtype=float).tobytes())
    h.update(json.dumps({
        "lam": spec.lam, "K": spec.K, "risk_mode": spec.risk_mode,
        "guardrails": {k: list(v) for k, v in sorted(spec.class_guardrails.items())},
        "groups": {k: sorted(v) for k, v in sorted(spec.class_groups.items())},
        "enforce": enforce_guardrails,
    }, sort_keys=True).encode())
    return h.hexdigest()[:16]


def enumerate_feasible(spec: ObjectiveSpec,
                       prefilter: str = "none") -> Tuple[List[Tuple[int, ...]], int]:
    """
    Candidate K-subsets. Returns (candidates, total_enumerated).

    prefilter="none"    every K-subset; the ALLOCATOR decides feasibility.
                        This is the correct ground truth for the bilevel problem.
    prefilter="counts"  only subsets passing the class-COUNT guardrails.

    Why the default changed
    -----------------------
    Count feasibility is exact only under equal weighting. Under continuous
    weights a subset holding 4 equity assets out of K=6 can still satisfy
    "Equity <= 65%" by weighting them lightly, so the count filter throws away
    genuinely feasible portfolios. At n=8, K=6 it discarded the true optimum and
    greedy selection appeared to beat the ground truth.

    Use prefilter="counts" only when deliberately restricting to the feasible
    set the QAOA layer actually searches — its cost table is equal-weighted, so
    it sees the count-based set. The difference between the two is a coupling
    approximation worth measuring and reporting, not hiding.
    """
    total = 0
    out = []
    for c in itertools.combinations(range(spec.n), spec.K):
        total += 1
        if prefilter == "none" or spec.feasible_subset(c):
            out.append(c)
    return out, total


def exact_optimum(spec: ObjectiveSpec,
                  allocator: Optional[Allocator] = None,
                  cache: bool = True,
                  cache_dir: Path = CACHE_DIR,
                  enforce_guardrails: bool = True,
                  prefilter: str = "none",
                  progress_every: int = 2000,
                  verbose: bool = True) -> ExactResult:
    """
    Exhaustive ground truth. Caches to disk keyed by the full problem definition,
    so changing lambda, K, the guardrails or the risk mode invalidates it
    automatically.
    """
    key = _spec_key(spec, enforce_guardrails)
    path = Path(cache_dir) / f"exact_{spec.n}_{spec.K}_{prefilter}_{key}.npz"
    if cache and path.exists():
        d = np.load(path, allow_pickle=True)
        if verbose:
            print(f"exact_optimum: loaded cache {path}")
        return ExactResult(
            best_subset=tuple(d["best_subset"].tolist()),
            best_weights=d["best_weights"],
            best_cost=float(d["best_cost"]),
            subsets=[tuple(s) for s in d["subsets"].tolist()],
            costs=d["costs"],
            status_counts=json.loads(str(d["status_counts"])),
            n_enumerated=int(d["n_enumerated"]),
            n_feasible=int(d["n_feasible"]),
            inner_solves=int(d["inner_solves"]),
            wall_clock=float(d["wall_clock"]),
            exhaustive=bool(d["exhaustive"]),
        )

    alloc = allocator or Allocator(spec, enforce_guardrails=enforce_guardrails)
    before = alloc.n_solves

    feasible, total = enumerate_feasible(spec, prefilter=prefilter)
    if verbose:
        print(f"exact_optimum: {total:,} K-subsets, {len(feasible):,} candidates "
              f"(prefilter={prefilter}); the allocator decides final feasibility")

    costs = np.full(len(feasible), np.inf)
    best_cost, best_subset, best_w = np.inf, None, None
    t0 = time.perf_counter()
    for i, sub in enumerate(feasible):
        a = alloc.solve(sub, use_memo=False)
        costs[i] = a.cost
        if a.ok and a.cost < best_cost:
            best_cost, best_subset, best_w = a.cost, a.subset, a.weights
        if verbose and progress_every and (i + 1) % progress_every == 0:
            el = time.perf_counter() - t0
            print(f"  {i+1:,}/{len(feasible):,}  {el:.0f}s  "
                  f"eta {el/(i+1)*(len(feasible)-i-1):.0f}s")
    wall = time.perf_counter() - t0

    if best_subset is None:
        raise RuntimeError("no feasible allocation found — check guardrails and bounds")

    keep = np.isfinite(costs)
    feasible = [s_ for s_, k_ in zip(feasible, keep) if k_]
    costs = costs[keep]

    res = ExactResult(
        best_subset=best_subset, best_weights=best_w, best_cost=float(best_cost),
        subsets=feasible, costs=costs,
        status_counts=dict(alloc.status_counts),
        n_enumerated=total, n_feasible=len(feasible),
        inner_solves=alloc.n_solves - before, wall_clock=wall, exhaustive=True,
    )

    if verbose:
        print(f"exact_optimum: {wall:.1f}s, {res.inner_solves:,} inner solves")
        print(f"  status: {res.status_counts}")
        print(f"  optimum {best_cost:.6f}  {[spec._name(i) for i in best_subset]}")
        g = res.gap_summary()
        print(f"  runner-up gap {g['runner_up_gap']:.6f} "
              f"({g['gap_pct_of_spread']:.2%} of spread), "
              f"{g['n_within_1pct_of_spread']} portfolios within 1% of spread")

    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            best_subset=np.array(best_subset), best_weights=best_w,
            best_cost=best_cost, subsets=np.array(feasible), costs=costs,
            status_counts=json.dumps(res.status_counts),
            n_enumerated=total, n_feasible=len(feasible),
            inner_solves=res.inner_solves, wall_clock=wall, exhaustive=True,
        )
        if verbose:
            print(f"  cached -> {path}")
    return res


__all__ = ["ExactResult", "exact_optimum", "enumerate_feasible", "CACHE_DIR"]
