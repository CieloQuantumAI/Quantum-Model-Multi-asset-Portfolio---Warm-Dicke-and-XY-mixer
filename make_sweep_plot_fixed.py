"""
Three-panel figure for the FIXED K=4 n-scaling sweep (gamma-init + bilevel
re-ranking), averaged over three seeds.

Panel A: approximation ratio vs n -- warm prior, quantum (mean, min/max over
         3 seeds), optimum (flat at 1.0).
Panel B: assets shared with the true optimum subset, vs n -- warm and quantum.
         (Out of K=4; 4/4 means the quantum pick IS the optimum.)
Panel C: (warm_ratio - quantum_ratio) averaged over seeds, min/max whiskers.
         Zero line marked. This is the panel that answers "does quantum beat
         its own warm start, and does that gap grow with n."

Usage:
    python3 make_sweep_plot_fixed.py results/sweep_n_K4_fixed_seed5.json \
                                      results/sweep_n_K4_fixed_seed6.json \
                                      results/sweep_n_K4_fixed_seed7.json \
                                      --out results/k4_scaling_trend_fixed.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths):
    return [json.loads(Path(p).read_text()) for p in paths]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="sweep_n JSON outputs, one per seed")
    ap.add_argument("--out", default="results/k4_scaling_trend_fixed.png")
    args = ap.parse_args()

    runs = load(args.inputs)
    ns_per_run = [set(r["n"] for r in run if "quantum_ratio" in r) for run in runs]
    ns = sorted(set.intersection(*ns_per_run)) if ns_per_run else []

    # K is read from the data, not assumed -- avoids a stale "K=4" label on a
    # K=6/K=8 sweep. All inputs must agree (mixing K values across seed files
    # would silently produce a nonsensical trend).
    Ks = {r["K"] for run in runs for r in run}
    if len(Ks) != 1:
        raise ValueError(f"inputs mix different K values: {Ks} -- pass seed files for one K only")
    K = Ks.pop()

    warm_ratio_by_n = {}
    warm_shared_by_n = {}
    q_ratio_by_n = {n: [] for n in ns}
    q_shared_by_n = {n: [] for n in ns}

    for run in runs:
        by_n = {r["n"]: r for r in run}
        for n in ns:
            r = by_n[n]
            warm_ratio_by_n[n] = r["warm_ratio"]
            warm_shared_by_n[n] = r["warm_assets_shared_with_optimum"]
            q_ratio_by_n[n].append(r["quantum_ratio"])
            q_shared_by_n[n].append(r["quantum_assets_shared_with_optimum"])

    warm = np.array([warm_ratio_by_n[n] for n in ns])
    warm_shared = np.array([warm_shared_by_n[n] for n in ns])
    q_mean = np.array([np.mean(q_ratio_by_n[n]) for n in ns])
    q_min = np.array([np.min(q_ratio_by_n[n]) for n in ns])
    q_max = np.array([np.max(q_ratio_by_n[n]) for n in ns])
    q_shared_mean = np.array([np.mean(q_shared_by_n[n]) for n in ns])
    q_shared_min = np.array([np.min(q_shared_by_n[n]) for n in ns])
    q_shared_max = np.array([np.max(q_shared_by_n[n]) for n in ns])

    delta_per_seed = {n: [warm_ratio_by_n[n] - qr for qr in q_ratio_by_n[n]] for n in ns}
    delta_mean = np.array([np.mean(delta_per_seed[n]) for n in ns])
    delta_min = np.array([np.min(delta_per_seed[n]) for n in ns])
    delta_max = np.array([np.max(delta_per_seed[n]) for n in ns])

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(18, 5.2))

    axA.plot(ns, warm, "o-", color="#d95f02", label="warm prior")
    axA.errorbar(ns, q_mean, yerr=[q_mean - q_min, q_max - q_mean],
                 fmt="s-", color="#1b9e77", label="quantum (mean, min/max, 3 seeds)",
                 capsize=3)
    axA.axhline(1.0, color="#7570b3", linestyle="--", label="classical optimum")
    axA.set_xlabel("n (universe size)")
    axA.set_ylabel("approximation ratio (cost / optimum cost)")
    axA.set_title("Panel A: approximation ratio vs n")
    axA.legend(fontsize=8)
    axA.grid(alpha=0.3)

    axB.plot(ns, warm_shared, "o-", color="#d95f02", label="warm prior")
    axB.errorbar(ns, q_shared_mean, yerr=[q_shared_mean - q_shared_min, q_shared_max - q_shared_mean],
                 fmt="s-", color="#1b9e77", label="quantum (mean, min/max, 3 seeds)",
                 capsize=3)
    axB.axhline(K, color="#7570b3", linestyle="--", label=f"optimum ({K}/{K})")
    axB.set_xlabel("n (universe size)")
    axB.set_ylabel(f"assets shared with true optimum subset (of K={K})")
    axB.set_title("Panel B: subset overlap with the optimum")
    axB.set_ylim(-0.2, K + 0.4)
    axB.legend(fontsize=8)
    axB.grid(alpha=0.3)

    axC.errorbar(ns, delta_mean, yerr=[delta_mean - delta_min, delta_max - delta_mean],
                 fmt="D-", color="#1b9e77", capsize=4)
    axC.axhline(0.0, color="black", linewidth=1)
    axC.set_xlabel("n (universe size)")
    axC.set_ylabel("warm_ratio - quantum_ratio (mean, min/max, 3 seeds)")
    axC.set_title("Panel C: quantum's improvement over its own warm start")
    axC.grid(alpha=0.3)

    seeds_str = ",".join(str(s) for s in sorted({Path(p).stem.split("seed")[-1] for p in args.inputs})) \
        if all("seed" in p for p in args.inputs) else f"{len(args.inputs)} runs"
    fig.suptitle(f"K={K} n-scaling AFTER gamma-init + bilevel re-ranking fixes (seeds: {seeds_str})")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

    print(f"\n{'n':>3} {'warm_ratio':>11} {'q_ratio_mean':>13} {'q_ratio_min':>12} {'q_ratio_max':>12} "
          f"{'delta_mean':>11} {'q_shared_mean':>14} {'warm_shared':>12}")
    for i, n in enumerate(ns):
        print(f"{n:>3} {warm[i]:>11.4f} {q_mean[i]:>13.4f} {q_min[i]:>12.4f} {q_max[i]:>12.4f} "
              f"{delta_mean[i]:>11.4f} {q_shared_mean[i]:>14.2f} {warm_shared[i]:>12}")


if __name__ == "__main__":
    main()
