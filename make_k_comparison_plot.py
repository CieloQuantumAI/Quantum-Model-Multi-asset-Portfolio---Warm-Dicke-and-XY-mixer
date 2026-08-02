"""
K-comparison plot across multiple n-scaling sweeps at different cardinalities
(e.g. K=4, K=5, K=6), each produced by sweep_n.py's --seeds multi-seed mode.

Panel A: quantum_ratio vs n, one line per K (mean over seeds, min/max whiskers).
         The classical-optimum line (ratio=1.0) is marked for reference.
Panel B: quantum_wall_clock vs n, one line per K (mean over seeds), log-scale y,
         since wall clock spans several orders of magnitude across the ladder.

K is read from each file's own data (the "K" field already present on every
row -- see make_sweep_plot_fixed.py, which made the same fix), NOT from the
filename or a CLI flag. Files for different K can be passed in any order,
mixed freely on one command line; grouping happens automatically. This also
means files at the SAME K but different seeds are automatically averaged
together, whether you pass 1 or 5 of them.

Usage:
    python3 make_k_comparison_plot.py \
        results/sweep_n_K4_fixed_seed5.json results/sweep_n_K4_fixed_seed6.json results/sweep_n_K4_fixed_seed7.json \
        results/sweep_n_K5_seed5.json        results/sweep_n_K5_seed6.json        results/sweep_n_K5_seed7.json \
        results/sweep_n_K6_seed5.json        results/sweep_n_K6_seed6.json        results/sweep_n_K6_seed7.json \
        --out results/k_comparison.png
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_and_group(paths):
    """Group rows by K, then by n. Returns {K: {n: [row, row, ...]}}.

    Rows without a quantum_ratio (n beyond the quantum ceiling, or a
    --classical-only run) are skipped -- this plot is specifically about the
    quantum curve, not the classical/warm-prior ones (see make_sweep_plot*.py
    for those).
    """
    by_k = defaultdict(lambda: defaultdict(list))
    skipped = 0
    for p in paths:
        rows = json.loads(Path(p).read_text())
        for r in rows:
            if "quantum_ratio" not in r or "quantum_wall_clock" not in r:
                skipped += 1
                continue
            by_k[r["K"]][r["n"]].append(r)
    if skipped:
        print(f"note: skipped {skipped} row(s) with no quantum_ratio/wall_clock "
              f"(n beyond the quantum ceiling, or a classical-only run)")
    return by_k


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+",
                    help="sweep_n seed JSON files, any mix of K values and seed counts")
    ap.add_argument("--out", default="results/k_comparison.png")
    args = ap.parse_args()

    by_k = load_and_group(args.inputs)
    if not by_k:
        raise ValueError("no rows with quantum_ratio found across the given inputs -- "
                         "check the file paths and that these are quantum (not "
                         "--classical-only) sweep outputs")

    Ks = sorted(by_k.keys())
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(Ks), 2)))

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.5))

    summary_rows = []
    for K, color in zip(Ks, colors):
        ns = sorted(by_k[K].keys())
        q_mean, q_min, q_max, wc_mean, wc_min, wc_max = [], [], [], [], [], []
        for n in ns:
            rows = by_k[K][n]
            qr = [r["quantum_ratio"] for r in rows]
            wc = [r["quantum_wall_clock"] for r in rows]
            q_mean.append(np.mean(qr)); q_min.append(np.min(qr)); q_max.append(np.max(qr))
            wc_mean.append(np.mean(wc)); wc_min.append(np.min(wc)); wc_max.append(np.max(wc))
            summary_rows.append((K, n, len(rows), np.mean(qr), np.mean(wc)))
        q_mean, q_min, q_max = np.array(q_mean), np.array(q_min), np.array(q_max)
        wc_mean, wc_min, wc_max = np.array(wc_mean), np.array(wc_min), np.array(wc_max)
        n_seeds = len(by_k[K][ns[0]])

        axA.errorbar(ns, q_mean, yerr=[q_mean - q_min, q_max - q_mean], fmt="o-",
                     color=color, label=f"K={K} ({n_seeds} seed{'s' if n_seeds != 1 else ''})",
                     capsize=3)
        axB.errorbar(ns, wc_mean, yerr=[wc_mean - wc_min, wc_max - wc_mean], fmt="s-",
                     color=color, label=f"K={K}", capsize=3)

    axA.axhline(1.0, color="black", linestyle="--", linewidth=1,
               label="classical optimum", zorder=0)
    axA.set_xlabel("n (universe size)")
    axA.set_ylabel("quantum approximation ratio (cost / optimum cost)")
    axA.set_title("Panel A: solution quality vs n, by K")
    axA.legend(fontsize=8)
    axA.grid(alpha=0.3)

    axB.set_yscale("log")
    axB.set_xlabel("n (universe size)")
    axB.set_ylabel("quantum wall clock (s, log scale)")
    axB.set_title("Panel B: quantum training + readout time vs n, by K")
    axB.legend(fontsize=8)
    axB.grid(alpha=0.3, which="both")

    fig.suptitle("QAOA scalability across cardinality K: solution quality vs. cost")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

    print(f"\n{'K':>3} {'n':>3} {'seeds':>5} {'quantum_ratio(mean)':>20} {'wall_clock(mean,s)':>20}")
    for K, n, nseeds, qr, wc in summary_rows:
        print(f"{K:>3} {n:>3} {nseeds:>5} {qr:>20.4f} {wc:>20.1f}")


if __name__ == "__main__":
    main()
