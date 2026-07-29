"""
Two-panel figure for the K=4 n-scaling sweep, averaged over three seeds.

Panel A: approximation ratio vs n -- warm prior, quantum, optimum (flat at 1.0).
Panel B: (warm_ratio - quantum_ratio) averaged over seeds, with min/max whiskers.
         This is the panel that answers "does quantum beat its own warm start,
         and does that gap grow with n."

Usage:
    python3 make_sweep_plot.py results/sweep_n_K4_seed5.json \
                                results/sweep_n_K4_seed6.json \
                                results/sweep_n_K4_seed7.json \
                                --out results/k4_scaling_trend.png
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
    runs = []
    for p in paths:
        runs.append(json.loads(Path(p).read_text()))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="sweep_n JSON outputs, one per seed")
    ap.add_argument("--out", default="results/k4_scaling_trend.png")
    args = ap.parse_args()

    runs = load(args.inputs)

    # n values with a quantum row in every seed run
    ns_per_run = [set(r["n"] for r in run if "quantum_ratio" in r) for run in runs]
    ns = sorted(set.intersection(*ns_per_run)) if ns_per_run else []

    warm_ratio_by_n = {}   # same across seeds (warm prior is deterministic given n)
    quantum_ratio_by_n = {n: [] for n in ns}

    for run in runs:
        by_n = {r["n"]: r for r in run}
        for n in ns:
            r = by_n[n]
            warm_ratio_by_n[n] = r["warm_ratio"]
            quantum_ratio_by_n[n] = quantum_ratio_by_n.get(n, [])
            quantum_ratio_by_n[n].append(r["quantum_ratio"])

    warm = np.array([warm_ratio_by_n[n] for n in ns])
    q_mean = np.array([np.mean(quantum_ratio_by_n[n]) for n in ns])
    q_min = np.array([np.min(quantum_ratio_by_n[n]) for n in ns])
    q_max = np.array([np.max(quantum_ratio_by_n[n]) for n in ns])

    delta = warm - q_mean                     # warm_ratio - quantum_ratio, mean over seeds
    delta_per_seed = {n: [warm_ratio_by_n[n] - qr for qr in quantum_ratio_by_n[n]] for n in ns}
    delta_min = np.array([min(delta_per_seed[n]) for n in ns])
    delta_max = np.array([max(delta_per_seed[n]) for n in ns])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.2))

    axA.plot(ns, warm, "o-", color="#d95f02", label="warm prior")
    axA.errorbar(ns, q_mean, yerr=[q_mean - q_min, q_max - q_mean],
                 fmt="s-", color="#1b9e77", label="quantum (mean, min/max over 3 seeds)",
                 capsize=3)
    axA.axhline(1.0, color="#7570b3", linestyle="--", label="classical optimum")
    axA.set_xlabel("n (universe size)")
    axA.set_ylabel("approximation ratio (cost / optimum cost)")
    axA.set_title("Panel A: approximation ratio vs n")
    axA.legend(fontsize=8)
    axA.grid(alpha=0.3)

    axB.errorbar(ns, delta, yerr=[delta - delta_min, delta_max - delta],
                 fmt="D-", color="#1b9e77", capsize=4)
    axB.axhline(0.0, color="black", linewidth=1)
    axB.set_xlabel("n (universe size)")
    axB.set_ylabel("warm_ratio - quantum_ratio  (mean, min/max over 3 seeds)")
    axB.set_title("Panel B: how much quantum improves on its own warm start")
    axB.grid(alpha=0.3)

    fig.suptitle("K=4 n-scaling: does the quantum step beat its warm prior, and does it grow with n?")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

    print(f"\n{'n':>3} {'warm_ratio':>11} {'quantum_ratio(mean)':>20} {'delta(mean)':>12} {'delta_min':>10} {'delta_max':>10}")
    for i, n in enumerate(ns):
        print(f"{n:>3} {warm[i]:>11.4f} {q_mean[i]:>20.4f} {delta[i]:>12.4f} {delta_min[i]:>10.4f} {delta_max[i]:>10.4f}")


if __name__ == "__main__":
    main()
