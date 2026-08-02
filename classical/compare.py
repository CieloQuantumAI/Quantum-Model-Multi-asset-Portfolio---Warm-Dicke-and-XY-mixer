"""
classical/compare.py
====================
The deliverable everyone actually reads: one table, thirty seconds, no code.

Run it:
    python3 -m classical.compare --n 16 --lam 1.2
    python3 -m classical.compare --n 16 --budget 9600 --quantum-result results/qaoa_n16.json

Two comparisons, and the second is the one that matters
--------------------------------------------------------
1. Unconstrained-budget: what each method achieves when allowed to run to its
   natural stopping point. Useful, but it compares a method given 9,600
   evaluations against a greedy pass given 50.

2. FIXED BUDGET: every heuristic gets exactly the number of inner solves the
   QAOA optimizer consumes (600 Nelder-Mead iterations x 16 restarts = 9,600 by
   the model spec's defaults). This is the honest fight, and it is the table to
   put in the writeup.

Feeding in the quantum result
-----------------------------
Pass --quantum-result pointing at a JSON file containing at least:
    {"subset": [0, 3, 5, ...], "inner_solves": 9600, "wall_clock": 12.3,
     "method": "QAOA XY + warm Dicke p=2"}
The subset is re-scored through the SAME allocator and the SAME objective, so
the quantum and classical numbers are directly comparable by construction.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from classical.exact import ExactResult, exact_optimum
from classical.heuristics import (ALL_HEURISTICS, Budget, HeuristicResult,
                                  greedy_backward, greedy_forward,
                                  relax_and_round, simulated_annealing,
                                  two_swap_local_search)
from classical.naive import all_naive
from data.universe_loader import load_universe
from portfolio.allocator import Allocator
from portfolio.metrics import Scorecard, score, scorecards_to_frame
from portfolio.objective import ObjectiveSpec

SPEC_DEFAULT_BUDGET = 600 * 16      # model spec: maxIter 600, R = 16 restarts


def run_benchmark(n_assets: int = 16, K: Optional[int] = None, lam: float = 1.2,
                  budget: int = SPEC_DEFAULT_BUDGET, seed: int = 5,
                  quantum_result: Optional[dict] = None,
                  n_days: int = 756, data_seed: int = 42,
                  verbose: bool = True,
                  universe: Optional[dict] = None,
                  cache: bool = True) -> Dict[str, object]:
    """
    universe : an already-built load_universe()-schema dict (e.g. from
        data.universe_loader.load_universe_from_csv) to use instead of a
        registry lookup. When given, n_assets/K/n_days/data_seed are ignored
        for loading purposes -- the universe dict's own n_assets/K are
        authoritative, same convention as portfolio_qaoa.adapter.
        build_qaoa_instance's `universe` parameter.
    cache    : passed straight through to classical.exact.exact_optimum.
        Set False for uploaded/user-supplied data so no derived result ever
        lands in the on-disk exact-optimum cache (cache/*.npz) -- see that
        module and README "Bring your own data" for why this matters for
        uploaded data specifically.
    """
    u = universe if universe is not None else load_universe(n_assets, n_days=n_days, seed=data_seed, K=K)
    spec = ObjectiveSpec.from_universe(u, lam=lam)

    if verbose:
        print("=" * 78)
        print(f"BENCHMARK  n={spec.n}  K={spec.K}  lambda={lam}  "
              f"risk={spec.risk_mode}  budget={budget:,} inner solves")
        print("=" * 78)

    alloc = Allocator(spec)

    # ── Tier 0: ground truth ────────────────────────────────────────────────
    exact = exact_optimum(spec, allocator=alloc, verbose=verbose, cache=cache)
    best_cost = exact.best_cost
    cards: List[Scorecard] = [
        score(spec, exact.best_weights, "EXACT (ground truth)", best_cost,
              inner_solves=exact.inner_solves, wall_clock=exact.wall_clock)
    ]

    # ── Tier 1: naive ───────────────────────────────────────────────────────
    for r in all_naive(spec, alloc, optimal_subset=exact.best_subset):
        c = score(spec, r.weights, r.method, best_cost)
        c.violations = c.violations + ([] if r.respects_cardinality else ["cardinality not enforced"])
        cards.append(c)

    # ── Tier 2: heuristics, natural stopping point ──────────────────────────
    natural: List[HeuristicResult] = []
    for fn in (greedy_forward, greedy_backward, relax_and_round):
        alloc_h = Allocator(spec)
        natural.append(fn(spec, alloc_h, Budget()))
    alloc_h = Allocator(spec)
    natural.append(two_swap_local_search(spec, alloc_h, Budget(), restarts=1, seed=seed))

    for r in natural:
        if r.weights is None:
            continue
        cards.append(score(spec, r.weights, f"{r.method} (natural stop)", best_cost,
                           inner_solves=r.inner_solves, wall_clock=r.wall_clock))

    # ── Tier 2: heuristics at FIXED BUDGET — the honest comparison ──────────
    fixed: List[HeuristicResult] = []
    for name, fn, kw in (
        ("two_swap_local_search", two_swap_local_search, dict(restarts=10_000, seed=seed)),
        ("simulated_annealing", simulated_annealing, dict(seed=seed, restarts=10_000)),
        ("relax_and_round", relax_and_round, dict(n_candidates=budget, seed=seed)),
    ):
        alloc_f = Allocator(spec)
        fixed.append(fn(spec, alloc_f, Budget(max_solves=budget), **kw))

    for r in fixed:
        if r.weights is None:
            continue
        cards.append(score(spec, r.weights, f"{r.method} @ {budget:,} solves", best_cost,
                           inner_solves=r.inner_solves, wall_clock=r.wall_clock))

    # ── the quantum result, scored through the identical pipeline ───────────
    if quantum_result:
        sub = tuple(sorted(int(i) for i in quantum_result["subset"]))
        a = alloc.solve(sub)
        label = quantum_result.get("method", "QAOA (hybrid)")
        card = score(spec, a.weights if a.ok else np.zeros(spec.n), label, best_cost,
                     inner_solves=int(quantum_result.get("inner_solves", 0)),
                     wall_clock=float(quantum_result.get("wall_clock", 0.0)))
        if not a.ok:
            card.violations.append(f"allocator status: {a.status}")
        cards.append(card)

    df = scorecards_to_frame(cards)
    df.insert(1, "rank", [exact.rank_of([i for i in range(spec.n) if c.weights[i] > 1e-6])
                          if c.n_held == spec.K else None for c in cards])

    if verbose:
        _print_table(df, exact, spec, budget)

    return {"spec": spec, "exact": exact, "cards": cards, "frame": df,
            "universe": u, "budget": budget}


def _print_table(df: pd.DataFrame, exact: ExactResult, spec: ObjectiveSpec, budget: int):
    cols = ["label", "cost", "approx_ratio", "rank", "sharpe", "expected_return",
            "volatility", "feasible", "inner_solves", "wall_clock"]
    show = df[cols].copy()
    show["cost"] = show["cost"].map(lambda v: f"{v:.6f}")
    show["approx_ratio"] = show["approx_ratio"].map(
        lambda v: "—" if not np.isfinite(v) else f"{v:.4f}")
    show["rank"] = show["rank"].map(lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{int(v):,}")
    for c in ("sharpe", "expected_return", "volatility"):
        show[c] = show[c].map(lambda v: f"{v:.4f}")
    show["wall_clock"] = show["wall_clock"].map(lambda v: f"{v:.2f}s")
    show["inner_solves"] = show["inner_solves"].map(lambda v: f"{int(v):,}")
    print("\n" + show.to_string(index=False))

    g = exact.gap_summary()
    print(f"\nGround truth: {exact.n_feasible:,} feasible subsets enumerated in "
          f"{exact.wall_clock:.1f}s, PROVABLY optimal.")
    print(f"  runner-up gap {g['runner_up_gap']:.6f} ({g['gap_pct_of_spread']:.2%} of spread); "
          f"{g['n_within_1pct_of_spread']} portfolios within 1% of spread")
    print(f"  random-guess baseline 1/|F| = {g['uniform_baseline']:.5%}")
    print(f"  allocator statuses: {exact.status_counts}")
    print(f"\nFixed-budget rows all received {budget:,} inner solves — the same work the")
    print("QAOA optimizer consumes at 600 Nelder-Mead iterations x 16 restarts.")


# ── the honest scaling table ────────────────────────────────────────────────

def scaling_table(K_of_n=None, ms_per_solve: float = 2.0) -> pd.DataFrame:
    """
    Replaces the "quantum advantage zone" chart.

    That chart plotted C(N,K) against qubit count and shaded everything above a
    billion as quantum territory. Three problems a reviewer raises immediately:

      1. Classical does not brute-force this. Cardinality-constrained
         mean-variance is a standard MIQP; branch-and-bound handles N = 50-200
         routinely. Enumeration is a strawman, not the classical state of the art.
      2. Qubit count is not QAOA's cost. The cost is circuit depth x shots x
         classical optimizer iterations, and there is no proven speedup here.
      3. The per-solve estimate was 0.1 ms. Measured: ~2 ms warm-started.

    This table reports what we can actually defend: enumeration cost, and where
    it stops being the right tool.
    """
    rows = []
    for n, K in (K_of_n or [(8, 4), (16, 8), (25, 10), (31, 12), (50, 10), (100, 15)]):
        c = math.comb(n, K)
        secs = c * ms_per_solve / 1000
        rows.append({
            "n": n, "K": K,
            "C(n,K)": f"{c:,}",
            "enumeration": _fmt_time(secs),
            "statevector 2^n": f"{2**n:,}" if n <= 40 else "—",
            "K-sector C(n,K)": f"{c:,}",
            "simulable": "yes" if c <= 5_000_000 else "no",
            "classical method of choice":
                "enumeration" if c <= 5_000_000 else "branch & bound / MIQP",
        })
    return pd.DataFrame(rows)


def _fmt_time(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{s/60:.1f}min"
    if s < 86400:
        return f"{s/3600:.1f}h"
    return f"{s/86400:.0f}d"


def main():
    ap = argparse.ArgumentParser(description="Classical benchmark for the hybrid model")
    ap.add_argument("--n", type=int, default=16, choices=[8, 16, 25, 31])
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--lam", type=float, default=1.2)
    ap.add_argument("--budget", type=int, default=SPEC_DEFAULT_BUDGET)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--quantum-result", type=str, default=None)
    ap.add_argument("--out", type=str, default="results")
    args = ap.parse_args()

    qr = None
    if args.quantum_result:
        qr = json.loads(Path(args.quantum_result).read_text())

    res = run_benchmark(args.n, args.K, args.lam, args.budget, args.seed, qr)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"benchmark_n{args.n}_lam{args.lam}.csv"
    res["frame"].to_csv(path, index=False)
    print(f"\nsaved -> {path}")

    print("\nSCALING — what enumeration actually costs (measured ~2 ms per inner solve)")
    print(scaling_table().to_string(index=False))


if __name__ == "__main__":
    main()
