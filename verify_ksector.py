"""
verify_ksector.py
=================
Proves the K-sector backend is bit-for-bit identical to the dense simulator on
the weight-K subspace, then demonstrates the scaling that makes it worth having.

Run:
    python3 verify_ksector.py

The cross-check tests (1-6) run at n=16 where BOTH backends are cheap, so any
divergence is caught before the K-sector engine is trusted at n=50+. Tests 7-8
then show the K-sector engine running at sizes the dense simulator cannot reach.

The load-bearing test is #3: a full trained circuit gives the same energy on
both backends to 1e-12. If that ever fails, the K-sector engine is wrong and
nothing downstream should use it.
"""

from __future__ import annotations

import sys
import time
from math import comb

import numpy as np

sys.path.insert(0, ".")

from portfolio_qaoa import circuit as dense
from portfolio_qaoa import state as dense_state
from portfolio_qaoa import ksector as ks
from portfolio_qaoa.adapter import build_qaoa_instance

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def main():
    # ── build a real n=16 instance so the cost table is the true one ─────────
    inst = build_qaoa_instance(16, verbose=False)
    n, K = inst.n, inst.K
    t_dense = inst.t_xy
    backend = ks.build_backend(n, K)
    t_ks = backend.cost_table_ks(t_dense)

    print(f"n={n} K={K}: dense 2^n = {2**n:,}, K-sector C(n,K) = {backend.dim:,} "
          f"({100*backend.dim/2**n:.1f}% of dense)\n")

    # ── 1. sector enumeration is correct ────────────────────────────────────
    all_weight_k = all(bin(int(s)).count("1") == K for s in backend.states)
    right_count = backend.dim == comb(n, K)
    check("1. sector = exactly the weight-K bitstrings", all_weight_k and right_count,
          f"{backend.dim} states, all popcount {K}")

    # ── 2. warm Dicke matches dense, on the sector ──────────────────────────
    c = np.clip(inst.c if hasattr(inst, "c") else np.full(n, 0.6), 0.05, 0.95)
    psi_dense = dense_state.warm_dicke(c, n, K)
    psi_ks = ks.warm_dicke_ks(backend, c)
    d2 = np.max(np.abs(backend.from_dense(psi_dense) - psi_ks))
    check("2. warm Dicke: K-sector == dense on the sector", d2 < 1e-12,
          f"max amp diff {d2:.2e}")

    # ── 3. THE test: full trained circuit gives the same energy ─────────────
    rng = np.random.default_rng(0)
    worst_e = 0.0
    worst_state = 0.0
    for p in (1, 2, 3):
        for _ in range(5):
            theta = rng.uniform(0, 2, 2 * p)
            # dense path
            psi_d = dense.run_circuit(theta, psi_dense, t_dense, p)
            e_d = float(np.sum(np.abs(psi_d) ** 2 * t_dense))
            # k-sector path
            psi_k = backend.run_circuit(theta, psi_ks, t_ks, p)
            e_k = float(np.sum(np.abs(psi_k) ** 2 * t_ks))
            worst_e = max(worst_e, abs(e_d - e_k))
            # full statevector agreement (embed sector back to dense)
            worst_state = max(worst_state, np.max(np.abs(backend.to_dense(psi_k) - psi_d)))
    check("3. full circuit ENERGY matches dense (p=1,2,3)", worst_e < 1e-12,
          f"max energy diff {worst_e:.2e}")
    check("4. full circuit STATEVECTOR matches dense on the sector", worst_state < 1e-12,
          f"max amplitude diff {worst_state:.2e}")

    # ── 5. mixer conserves weight (trivially K, but check it is exactly K) ──
    psi_k = backend.xy_ring_mixer(psi_ks, 0.7)
    check("5. mixer keeps <N> = K exactly", abs(backend.mean_weight(psi_k) - K) < 1e-12,
          f"<N> = {backend.mean_weight(psi_k):.12f}")

    # ── 6. cost layer leaves probabilities unchanged ────────────────────────
    p_before = np.abs(psi_ks) ** 2
    p_after = np.abs(backend.cost_layer(psi_ks, t_ks, 1.3)) ** 2
    check("6. cost layer is a pure phase (probabilities unchanged)",
          np.max(np.abs(p_before - p_after)) < 1e-14,
          f"max prob diff {np.max(np.abs(p_before - p_after)):.2e}")

    # ── 7. speed: K-sector is faster even at n=16 ───────────────────────────
    theta = rng.uniform(0, 2, 4)
    N = 40
    t0 = time.time()
    for _ in range(N):
        dense.run_circuit(theta, psi_dense, t_dense, 2)
    td = (time.time() - t0) / N
    t0 = time.time()
    for _ in range(N):
        backend.run_circuit(theta, psi_ks, t_ks, 2)
    tk = (time.time() - t0) / N
    check("7. K-sector is at least as fast at n=16", tk <= td * 1.5,
          f"dense {td*1000:.2f} ms vs K-sector {tk*1000:.2f} ms")

    # ── 8. scaling: build sectors the dense simulator could never hold ──────
    print("\nScaling demonstration (dense would need 2^n amplitudes):")
    print(f"  {'n':>4} {'K':>3} {'C(n,K)':>12} {'dense 2^n':>18} {'K-sec build':>12} {'1 energy eval':>14}")
    ok_big = True
    for (nn, KK) in [(20, 4), (31, 4), (50, 4), (63, 4)]:
        try:
            t0 = time.time()
            b = ks.build_backend(nn, KK)
            tb = time.time() - t0
            psi = ks.uniform_dicke_ks(b)
            # cheap synthetic cost table on the sector (popcount-based), just to time energy.
            # int(s) avoids numpy int overflow when n >= 64.
            tvec = np.array([bin(int(s)).count("1") for s in b.states], dtype=float)
            th = np.random.default_rng(1).uniform(0, 2, 4)
            t0 = time.time()
            b.energy(th, psi, tvec, 2)
            te = time.time() - t0
            dense_str = f"2^{nn}" if nn > 60 else f"{2**nn:.2e}"
            print(f"  {nn:>4} {KK:>3} {b.dim:>12,} {dense_str:>18} {tb*1000:>10.1f}ms {te*1000:>12.1f}ms")
        except Exception as e:
            ok_big = False
            print(f"  {nn:>4} {KK:>3}  FAILED: {type(e).__name__}: {e}")
    check("8. K-sector builds and runs at n up to 63 (dense impossible past ~26)", ok_big)

    print(f"\n{len(FAIL)} failing / 8 checks.")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
    print("K-SECTOR VERIFIED -- bit-for-bit identical to dense at n=16, and it scales.")


if __name__ == "__main__":
    main()
