"""Phase 5 -- time a single energy evaluation at n=16 on THIS machine, then
extrapolate to n=25 via the 2^n * n scaling the task specifies. Does not run
n=25 -- arithmetic only, per instructions.
"""
import time

import numpy as np

from portfolio_qaoa.adapter import build_qaoa_instance
from portfolio_qaoa.state import warm_dicke
from portfolio_qaoa.warmstart import warm_greedy
from portfolio_qaoa.circuit import energy

inst = build_qaoa_instance(16, verbose=False)
n, K = inst.n, inst.K
c = warm_greedy(inst.mu, inst.sigma, K, eps=0.15)
psi0 = warm_dicke(c, n, K)
t = inst.t_xy

rng = np.random.default_rng(0)

# Warm up (first call pays import/JIT-ish overhead in numpy's BLAS paths).
theta_p1 = rng.uniform(0, 2, size=2)
_ = energy(theta_p1, psi0, t, 1)

N_TRIALS = 30
times = []
for _ in range(N_TRIALS):
    theta_p1 = rng.uniform(0, 2, size=2)
    t0 = time.perf_counter()
    energy(theta_p1, psi0, t, 1)
    times.append(time.perf_counter() - t0)

times = np.array(times)
mean_ms = times.mean() * 1000
median_ms = np.median(times) * 1000
std_ms = times.std() * 1000
print(f"n={n}: single p=1 energy() eval over {N_TRIALS} trials: "
      f"mean={mean_ms:.3f} ms, median={median_ms:.3f} ms, std={std_ms:.3f} ms")

# ---- 2^n * n extrapolation to n=25 -----------------------------------------
n_small, n_big = 16, 25
scale = (2 ** n_big * n_big) / (2 ** n_small * n_small)
per_eval_big_ms = median_ms * scale
per_eval_big_s = per_eval_big_ms / 1000.0

print(f"\nscaling factor (2^{n_big}*{n_big})/(2^{n_small}*{n_small}) = {scale:,.1f}x")
print(f"extrapolated n=25 time per energy eval: {per_eval_big_ms:,.0f} ms = {per_eval_big_s:,.1f} s")

# ---- per-trained-row and full-table extrapolation --------------------------
evals_per_restart = 600 * 2       # ~600 iterations x ~2 evals/iter (reflect+one more, typically)
R_values = {"p<=2 (R=8)": 8, "p=3 (R=16)": 16}
print()
for label, R in R_values.items():
    evals_per_row = evals_per_restart * R
    row_hours = evals_per_row * per_eval_big_s / 3600.0
    print(f"per trained row, {label}: {evals_per_row:,} evals -> {row_hours:,.1f} hours")

n_rows = 14  # actual REFERENCE_ROWS count in run.py (1+1+3+3+1+1+1+1+1+1)
# run.py's cmd_table hard-codes R=16 for EVERY row when reproducing the
# reference table (matching the spec's "Exact settings used: R=16 restarts"),
# overriding Alg 10's own p<=2 -> R=8 default rule. Use that for the estimate.
total_evals = n_rows * evals_per_restart * 16
total_hours = total_evals * per_eval_big_s / 3600.0
print(f"\nfull {n_rows}-row reference table, R=16 for every row (as cmd_table actually runs it): "
      f"{total_evals:,} evals -> {total_hours:,.0f} hours (~{total_hours/24:.0f} days)")

# ---- memory ------------------------------------------------------------
bytes_per_amp = 16  # complex128
mem_gb = (2 ** n_big) * bytes_per_amp / 1e9
print(f"\nmemory for one n={n_big} dense statevector: {2**n_big:,} amplitudes x {bytes_per_amp} bytes "
      f"= {mem_gb:.3f} GB (before mixer temporaries)")
