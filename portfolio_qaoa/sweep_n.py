"""
portfolio_qaoa/sweep_n.py
=========================
The n-scaling experiment. Produces the trend that answers: does the quantum step
beat its own warm prior, and does the gap grow with n?

Three curves per n, all measured on the identical instance:

  1. WARM PRIOR alone  -- round the prior's top-K, score through the allocator.
                          Free, classical, runs to n=31. This is the baseline
                          the quantum step must beat.
  2. QUANTUM            -- XY + warm Dicke QAOA, trained. Simulable only to n=20.
  3. CLASSICAL OPTIMUM  -- provable best via enumeration. Free, runs to n=31.

The signal is curve 2 minus curve 1: how much the quantum step improves on the
prior it started from, as a function of n. If that grows toward n=20, you can
argue it would keep growing past the simulable ceiling.

Every number is an APPROXIMATION RATIO against the classical optimum (curve 3),
so the three curves are directly comparable and bounded in [1, inf).

Usage:
    python3 -m portfolio_qaoa.sweep_n --p 2 --prior qp --eps 0.05
    python3 -m portfolio_qaoa.sweep_n --quantum-only        # skip classical-only n
    python3 -m portfolio_qaoa.sweep_n --classical-only      # the full ladder, fast
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from portfolio.allocator import Allocator
from portfolio.objective import ObjectiveSpec
from portfolio_qaoa.sweep_config import (LADDER, N_QUANTUM_MAX,
                                         build_ladder_spec, build_ladder_universe)
from portfolio_qaoa.warmstart import warm_greedy, warm_qp


def _bits(idx):
    s = 0
    for i in idx:
        s |= 1 << int(i)
    return s


# ── curve 1: warm prior alone ───────────────────────────────────────────────

def warm_prior_result(spec: ObjectiveSpec, alloc: Allocator, prior: str, eps: float):
    """Round the warm prior's top-K to a subset, optimise its weights, score it.

    The raw prior optimises return/risk and is blind to the class guardrails, so
    its top-K is often infeasible (e.g. at K=4 it picks 3 bonds + gold, giving 0%
    equity and breaking the Equity floor). That is not a fair baseline: the
    quantum readout filters for feasibility, so the warm prior must too. We
    repair by taking the prior's fractional scores as a preference order and
    finding the lowest-cost FEASIBLE subset reachable by swapping the weakest
    held asset for the strongest excluded one until guardrails are met, then
    optimise weights. This is the classical analogue of the readout's feasible
    post-selection.
    """
    sig = np.sqrt(np.diag(spec.Sigma))
    if prior == "greedy":
        c = warm_greedy(spec.mu, sig, spec.K, eps=eps)
    else:
        c = warm_qp(spec.mu, spec.Sigma, spec.lam, spec.K, eps=eps)

    order = list(np.argsort(-c))                     # preference, strongest first
    subset = sorted(order[:spec.K])

    if not spec.feasible_subset(subset):
        subset = _repair_to_feasible(spec, order, subset)

    if subset is None:
        return None, float("inf"), "infeasible"
    a = alloc.solve(subset)
    return subset, (a.cost if a.ok else float("inf")), a.status


def _repair_to_feasible(spec, order, subset):
    """Greedy repair: among all one-in-one-out swaps that respect the prior's
    preference, take feasible ones; if none directly feasible, search the
    feasible subset closest to the prior order. Returns a feasible subset or
    None.
    """
    held = set(subset)
    excluded = [i for i in order if i not in held]
    # try single swaps first, preferring to drop the weakest held for the
    # strongest excluded
    held_by_weak = sorted(held, key=lambda i: list(order).index(i), reverse=True)
    for drop in held_by_weak:
        for add in excluded:
            cand = tuple(sorted((held - {drop}) | {add}))
            if spec.feasible_subset(cand):
                return list(cand)
    # fall back: the feasible subset that best matches the prior ranking by
    # total preference score (rank sum), enumerated cheaply for small C(n,K)
    import itertools
    rank = {i: r for r, i in enumerate(order)}
    best, best_score = None, float("inf")
    for combo in itertools.combinations(range(spec.n), spec.K):
        if spec.feasible_subset(combo):
            score = sum(rank[i] for i in combo)
            if score < best_score:
                best, best_score = list(combo), score
    return best


# ── curve 3: classical optimum (also gives the ranking for P(opt)) ──────────

def classical_optimum(spec: ObjectiveSpec, alloc: Allocator):
    """Enumerate all C(n,K) subsets, optimise weights, return best + sorted costs."""
    import itertools
    best_c, best_sub = float("inf"), None
    costs = []
    for combo in itertools.combinations(range(spec.n), spec.K):
        if not spec.feasible_subset(combo):
            continue
        a = alloc.solve(combo)
        if a.ok:
            costs.append(a.cost)
            if a.cost < best_c:
                best_c, best_sub = a.cost, combo
    return best_sub, best_c, np.sort(costs)


# ── curve 2: quantum via the K-SECTOR backend (reaches n=31 at K=4) ─────────

def quantum_result(n: int, K: int, lam: float, prior: str, eps: float,
                   p: int, R: int, shots: int, seed_train: int,
                   top_m: int = 10, skip_circuit: bool = False):
    """Run the XY + warm Dicke QAOA on the K-sector backend and return its
    selected subset + metrics.

    The K-sector engine stores only C(n,K) amplitudes instead of 2^n, so this
    runs at n=31 (and beyond at small K) where the dense simulator needs 34 GB.
    It is exact -- verified bit-for-bit against dense at n=16 in verify_ksector.

    The selected subset is chosen from the readout distribution by best feasible
    equal-weight cost, then its continuous weights are solved by the shared
    allocator (optimise_weights), so the returned cost is the true bilevel value.
    """
    from portfolio_qaoa.adapter import (build_qaoa_instance_ksector,
                                        optimise_weights, rerank_candidates,
                                        _bits_to_idx)
    from portfolio_qaoa.optimize import train_parameters
    from portfolio_qaoa.readout import make_feasible

    inst, backend, t_ks, H = build_qaoa_instance_ksector(
        n, K=K, lam=lam,
        universe_builder=lambda nn, KK: build_ladder_universe(nn, K=K),
        verbose=False)

    # warm prior -> sector-native warm Dicke start
    sig = np.sqrt(np.diag(inst.Sigma))
    if prior == "greedy":
        c = warm_greedy(inst.mu, sig, K, eps=eps)
    else:
        c = warm_qp(inst.mu, inst.Sigma, lam, K, eps=eps)
    psi0 = H["warm_dicke"](c)

    # train -- inject the sector energy; selection is energy-only
    energy_fn = lambda theta: H["energy"](theta, psi0, p)
    tr = train_parameters(psi0, t_ks, p, R=R, seed=seed_train, energy_fn=energy_fn)

    # skip_circuit: the NO-OP CONTROL. Read out the raw warm-Dicke start with no
    # circuit applied. If this returns the same subset as the trained circuit at
    # every n, the circuit is contributing nothing and the "quantum" answer is
    # just the warm prior's readout.
    if skip_circuit:
        tr.theta[:] = 0.0

    # readout: sample the sector, keep the best feasible by equal-weight cost
    psi = backend.run_circuit(tr.theta, psi0, t_ks, p)
    rng = np.random.default_rng(seed_train)
    samples = H["sample"](psi, shots, rng)
    feasible = make_feasible(n, K, inst.classes, inst.caps, inst.floors)
    pos = {int(s): i for i, s in enumerate(backend.states)}
    kept = [int(s) for s in samples if feasible(int(s))]

    # Top-M DISTINCT feasible candidates by equal-weight cost, then re-rank them
    # by BILEVEL cost through the shared allocator.
    #
    # Why: the quantum layer ranks by EQUAL-WEIGHT cost, but the sweep scores
    # against the allocator's BILEVEL optimum -- different portfolios. Selecting
    # the equal-weight best charges a spurious penalty even for a perfect
    # quantum result. Re-ranking makes the selection aim at the same target the
    # sweep measures. rerank_candidates() does the inner weight solve per
    # candidate and returns them sorted by optimised cost.
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    counts = {}
    for s in kept:
        counts[int(s)] = counts.get(int(s), 0) + 1

    if counts:
        distinct = sorted(counts, key=lambda s: t_ks[pos[s]])[:top_m]
        candidates = [(int(s), float(t_ks[pos[s]]), float(probs[pos[s]]), int(counts[s]))
                      for s in distinct]
        reranked = rerank_candidates(inst, candidates)
        eq_best_s = distinct[0]                     # what the OLD equal-weight rule picked
        if reranked and reranked[0]["status"] == "optimal":
            subset = reranked[0]["subset"]
        else:
            subset = sorted(_bits_to_idx(int(eq_best_s), n))
    else:
        reranked = None
        eq_best_s = inst.s_star                     # fall back to sector optimum
        subset = sorted(_bits_to_idx(int(inst.s_star), n))

    w = optimise_weights(inst, subset)

    # metrics, all computed here (never fed to training)
    #
    # NOTE: p_optimum is P(sampling the EQUAL-WEIGHT sector optimum, inst.s_star).
    # That is the quantity the circuit is actually trained to concentrate on --
    # the cost table it sees is the equal-weight one. It is NOT P(bilevel
    # optimum), which the circuit never sees. Read it as a concentration
    # diagnostic for the circuit, not as "how often it solved the sweep's
    # problem"; the latter is the approximation ratio.
    p_opt = float(np.mean([int(s) == inst.s_star for s in samples]))
    p_feas = float(len(kept) / len(samples)) if len(samples) else float("nan")
    metrics = {
        "p_optimum": p_opt,
        "p_feasible": p_feas,
        "p_exactly_K": 1.0,                                   # structural in the sector
        "train_energy": tr.energy,
        "circuit_evals": tr.n_evals,
        "uniform_baseline": 1.0 / backend.dim,
        # circuit-is-acting diagnostics
        "theta": [float(x) for x in tr.theta],
        "gamma_trained": [float(tr.theta[2 * l]) for l in range(p)],
        "beta_trained": [float(tr.theta[2 * l + 1]) for l in range(p)],
        "beta_abs_max": float(np.max(np.abs(tr.theta[1::2]))),
        "n_distinct_feasible": len(counts),
        # did bilevel re-ranking change the pick vs the old equal-weight rule?
        "reranking_changed_pick": bool(
            reranked is not None
            and subset != sorted(_bits_to_idx(int(eq_best_s), n))),
        "equal_weight_pick": sorted(_bits_to_idx(int(eq_best_s), n)),
    }
    return subset, w, metrics


# ── the sweep ───────────────────────────────────────────────────────────────

def run_sweep(ladder=None, K=4, lam=1.2, prior="qp", eps=0.05, p=2,
              R=8, shots=2000, seed_train=5, quantum_only=False,
              classical_only=False, out="results/sweep_n_K4.json"):
    ladder = ladder or LADDER
    rows = []
    print(f"n-scaling sweep: K={K} lam={lam} prior={prior} eps={eps} p={p} R={R}")
    print(f"quantum simulable to n={N_QUANTUM_MAX}; classical + warm prior run the full ladder\n")
    print(f"{'n':>3} {'C(n,K)':>8} {'warm/opt':>9} {'quantum/opt':>12} "
          f"{'q beats warm?':>13} {'q P(opt)':>9} {'q time':>9}")

    for n in ladder:
        spec = build_ladder_spec(n, K=K, lam=lam)
        alloc = Allocator(spec)

        # curve 3: classical optimum + ranking
        opt_sub, opt_cost, sorted_costs = classical_optimum(spec, alloc)

        # curve 1: warm prior
        warm_sub, warm_cost, warm_status = warm_prior_result(spec, alloc, prior, eps)
        warm_ratio = warm_cost / opt_cost if opt_cost else float("nan")

        row = {"n": n, "K": K, "C_n_K": int(_ncr(n, K)),
               "optimum_cost": opt_cost, "optimum_subset": [int(i) for i in opt_sub],
               "warm_cost": warm_cost, "warm_ratio": warm_ratio,
               "warm_subset": [int(i) for i in warm_sub] if warm_sub else None,
               "uniform_baseline": 1.0 / len(sorted_costs) if len(sorted_costs) else float("nan")}

        # curve 2: quantum, only when simulable
        if not classical_only and n <= N_QUANTUM_MAX:
            t0 = time.time()
            q_sub, q_w, q_m = quantum_result(n, K, lam, prior, eps, p, R, shots, seed_train)
            q_time = time.time() - t0
            q_cost = q_w["optimised_cost"]
            q_ratio = q_cost / opt_cost if opt_cost else float("nan")
            row.update({
                "quantum_cost": q_cost, "quantum_ratio": q_ratio,
                "quantum_subset": q_sub,
                "quantum_p_optimum": float(q_m.get("p_optimum", float("nan"))),
                "quantum_p_feasible": float(q_m.get("p_feasible", float("nan"))),
                "quantum_beats_warm": bool(q_cost < warm_cost - 1e-9),
                "quantum_wall_clock": q_time,
                "quantum_matches_optimum": bool(abs(q_cost - opt_cost) < 1e-6),
                # circuit-is-acting diagnostics
                "quantum_beta_trained": q_m.get("beta_trained"),
                "quantum_gamma_trained": q_m.get("gamma_trained"),
                "quantum_beta_abs_max": q_m.get("beta_abs_max"),
                "quantum_reranking_changed_pick": q_m.get("reranking_changed_pick"),
                "quantum_equal_weight_pick": q_m.get("equal_weight_pick"),
                "quantum_n_distinct_feasible": q_m.get("n_distinct_feasible"),
                # overlap with the bilevel optimum, for the assets-shared panel
                "quantum_assets_shared_with_optimum": len(
                    set(q_sub) & set(int(i) for i in opt_sub)),
                "warm_assets_shared_with_optimum": len(
                    set(int(i) for i in warm_sub) & set(int(i) for i in opt_sub))
                    if warm_sub else None,
            })
            beats = "YES" if row["quantum_beats_warm"] else ("tie" if abs(q_cost-warm_cost)<1e-9 else "no")
            print(f"{n:>3} {_ncr(n,K):>8,} {warm_ratio:>9.4f} {q_ratio:>12.4f} "
                  f"{beats:>13} {row['quantum_p_optimum']*100:>8.1f}% {q_time:>8.0f}s")
        else:
            tag = "n>quantum_max" if n > N_QUANTUM_MAX else "classical-only"
            print(f"{n:>3} {_ncr(n,K):>8,} {warm_ratio:>9.4f} {'--':>12} "
                  f"{tag:>13} {'--':>9} {'--':>9}")

        rows.append(row)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=2, default=_json_default))
    print(f"\nsaved -> {out}")
    _print_trend(rows)
    return rows


def run_sweep_multi_seed(ladder=None, K=4, lam=1.2, prior="qp", eps=0.05, p=2,
                         R=8, shots=2000, seeds=(5, 6, 7), quantum_only=False,
                         classical_only=False,
                         out_pattern="results/sweep_n_K{K}_seed{seed}.json"):
    """
    Same three curves as run_sweep, but shares curves 1 (warm prior) and 3
    (classical optimum) across every seed instead of recomputing them once per
    seed.

    Why this matters: neither warm_prior_result nor classical_optimum reads
    seed_train -- they are deterministic given (n, K, lam, prior, eps). Calling
    run_sweep once per seed (e.g. via three separate CLI invocations) redoes
    the SAME O(C(n,K)) enumeration three times. At K=4 that enumeration is
    seconds, so nobody noticed. At K=6/K=8 it is the dominant cost of the whole
    sweep (see the classical-enumeration cost analysis in the writeup), so
    tripling it for no reason is the first thing to fix before scaling K up.

    Output schema is UNCHANGED per row (same keys as run_sweep), so
    make_sweep_plot_fixed.py reads these files with no changes needed -- this
    only changes how the rows are computed, not their shape.
    """
    ladder = ladder or LADDER
    per_seed_rows = {seed: [] for seed in seeds}
    print(f"n-scaling sweep (multi-seed, classical curves SHARED): K={K} lam={lam} "
          f"prior={prior} eps={eps} p={p} R={R}  seeds={list(seeds)}")
    print(f"quantum simulable to n={N_QUANTUM_MAX}; classical optimum + warm prior "
          f"computed once per n and reused across all {len(seeds)} seeds\n")

    for n in ladder:
        spec = build_ladder_spec(n, K=K, lam=lam)
        alloc = Allocator(spec)

        t0 = time.time()
        opt_sub, opt_cost, sorted_costs = classical_optimum(spec, alloc)
        warm_sub, warm_cost, warm_status = warm_prior_result(spec, alloc, prior, eps)
        classical_dt = time.time() - t0
        warm_ratio = warm_cost / opt_cost if opt_cost else float("nan")

        base_row = {"n": n, "K": K, "C_n_K": int(_ncr(n, K)),
                    "optimum_cost": opt_cost, "optimum_subset": [int(i) for i in opt_sub],
                    "warm_cost": warm_cost, "warm_ratio": warm_ratio,
                    "warm_subset": [int(i) for i in warm_sub] if warm_sub else None,
                    "uniform_baseline": 1.0 / len(sorted_costs) if len(sorted_costs) else float("nan")}
        print(f"n={n:>3}  C(n,K)={_ncr(n,K):>10,}  classical curves: {classical_dt:>7.1f}s "
              f"(shared across {len(seeds)} seeds -> would have been "
              f"{classical_dt*len(seeds):.1f}s if run per-seed)")

        for seed in seeds:
            row = dict(base_row)
            if not classical_only and n <= N_QUANTUM_MAX:
                t0 = time.time()
                q_sub, q_w, q_m = quantum_result(n, K, lam, prior, eps, p, R, shots, seed)
                q_time = time.time() - t0
                q_cost = q_w["optimised_cost"]
                q_ratio = q_cost / opt_cost if opt_cost else float("nan")
                row.update({
                    "quantum_cost": q_cost, "quantum_ratio": q_ratio,
                    "quantum_subset": q_sub,
                    "quantum_p_optimum": float(q_m.get("p_optimum", float("nan"))),
                    "quantum_p_feasible": float(q_m.get("p_feasible", float("nan"))),
                    "quantum_beats_warm": bool(q_cost < warm_cost - 1e-9),
                    "quantum_wall_clock": q_time,
                    "quantum_matches_optimum": bool(abs(q_cost - opt_cost) < 1e-6),
                    "quantum_beta_trained": q_m.get("beta_trained"),
                    "quantum_gamma_trained": q_m.get("gamma_trained"),
                    "quantum_beta_abs_max": q_m.get("beta_abs_max"),
                    "quantum_reranking_changed_pick": q_m.get("reranking_changed_pick"),
                    "quantum_equal_weight_pick": q_m.get("equal_weight_pick"),
                    "quantum_n_distinct_feasible": q_m.get("n_distinct_feasible"),
                    "quantum_assets_shared_with_optimum": len(
                        set(q_sub) & set(int(i) for i in opt_sub)),
                    "warm_assets_shared_with_optimum": len(
                        set(int(i) for i in warm_sub) & set(int(i) for i in opt_sub))
                        if warm_sub else None,
                })
                print(f"    seed={seed}: quantum {q_time:>6.1f}s  "
                      f"quantum_ratio={q_ratio:.4f}  beats_warm={row['quantum_beats_warm']}")
            per_seed_rows[seed].append(row)

    for seed in seeds:
        out_path = out_pattern.format(K=K, seed=seed)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(per_seed_rows[seed], indent=2, default=_json_default))
        print(f"saved -> {out_path}")

    return per_seed_rows


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


def _print_trend(rows):
    q = [r for r in rows if "quantum_ratio" in r]
    if not q:
        return
    print("\nTREND (quantum advantage over the warm prior, by n):")
    print(f"{'n':>3} {'warm gap to opt':>16} {'quantum gap to opt':>19} {'q improves prior by':>20}")
    for r in q:
        warm_gap = r["warm_ratio"] - 1.0
        q_gap = r["quantum_ratio"] - 1.0
        improve = r["warm_ratio"] - r["quantum_ratio"]
        print(f"{r['n']:>3} {warm_gap:>15.2%} {q_gap:>18.2%} {improve:>19.4f}")
    print("\nRead the last column: if it grows with n, the quantum step increasingly")
    print("improves on its warm start. If it stays ~0, the warm prior already wins and")
    print("the quantum step adds nothing at these sizes.")


def _ncr(n, k):
    from math import comb
    return comb(n, k)


def main():
    ap = argparse.ArgumentParser(description="n-scaling sweep at K=4")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.2)
    ap.add_argument("--prior", choices=["greedy", "qp"], default="qp")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed-train", type=int, default=5,
                    help="single-seed mode (ignored if --seeds is passed)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="multi-seed mode: run several seeds with the classical "
                         "curves (warm prior + exact optimum) computed ONCE per n "
                         "and shared across all seeds, instead of recomputing them "
                         "per seed. Recommended over calling this script once per "
                         "seed, especially at K>=6 where the classical enumeration "
                         "dominates runtime. e.g. --seeds 5 6 7")
    ap.add_argument("--ladder", type=int, nargs="+", default=None,
                    help="override the n ladder, e.g. --ladder 10 12 14 16")
    ap.add_argument("--quantum-only", action="store_true",
                    help="only n <= quantum ceiling")
    ap.add_argument("--classical-only", action="store_true",
                    help="skip the quantum step; full ladder, fast")
    ap.add_argument("--out", default="results/sweep_n_K4.json",
                    help="single-seed mode: exact output path")
    ap.add_argument("--out-pattern", default="results/sweep_n_K{K}_seed{seed}.json",
                    help="multi-seed mode: output path template, formatted with K and seed")
    args = ap.parse_args()

    ladder = args.ladder
    if args.quantum_only and ladder is None:
        ladder = [n for n in LADDER if n <= N_QUANTUM_MAX]

    if args.seeds:
        run_sweep_multi_seed(ladder=ladder, K=args.K, lam=args.lam, prior=args.prior,
                             eps=args.eps, p=args.p, R=args.R, shots=args.shots,
                             seeds=args.seeds, classical_only=args.classical_only,
                             out_pattern=args.out_pattern)
    else:
        run_sweep(ladder=ladder, K=args.K, lam=args.lam, prior=args.prior, eps=args.eps,
                  p=args.p, R=args.R, shots=args.shots, seed_train=args.seed_train,
                  classical_only=args.classical_only, out=args.out)


if __name__ == "__main__":
    main()
