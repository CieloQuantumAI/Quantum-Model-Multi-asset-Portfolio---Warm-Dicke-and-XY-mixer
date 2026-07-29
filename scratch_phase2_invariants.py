"""Phase 2 -- five load-bearing invariant checks on the real n=16 instance.
Ad hoc validation script, not part of the permanent test suites.
"""
import sys
from math import comb

import numpy as np

from portfolio_qaoa.adapter import build_qaoa_instance, _bits_to_idx
from portfolio_qaoa.state import warm_dicke, uniform_dicke, warm_product, uniform_state
from portfolio_qaoa.circuit import cost_layer, xy_ring_mixer, x_mixer, run_circuit_generic
from portfolio_qaoa.optimize import nelder_mead
from portfolio_qaoa.cost import build_cost_table
from portfolio_qaoa.warmstart import warm_greedy

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def p_exactly_k(psi, n, K):
    probs = np.abs(psi) ** 2
    return sum(probs[s] for s in range(1 << n) if bin(s).count("1") == K)


def main():
    inst = build_qaoa_instance(16, verbose=True)
    n, K = inst.n, inst.K
    print(f"\ninstance: n={n} K={K} C(n,K)={comb(n, K)} 2^n={2**n} "
          f"feasible fraction of K-sector reported below\n")

    expected_frac = comb(n, K) / 2 ** n

    # ---- Check 1: cardinality conservation from a uniform start ----------
    rng = np.random.default_rng(2024)
    worst1 = 0.0
    for trial in range(6):
        gamma, beta = rng.uniform(0, 2, size=2)
        psi = uniform_state(n)
        psi = cost_layer(psi, inst.t_xy, gamma)
        psi = xy_ring_mixer(psi, beta, n)
        pk = p_exactly_k(psi, n, K)
        worst1 = max(worst1, abs(pk - expected_frac))
    check("1. cardinality conservation: P(exactly K) == C(16,8)/2^16 at random (g,b)",
          worst1 < 1e-10,
          f"C(16,8)/2^16={expected_frac:.6f} ({expected_frac*100:.2f}%), "
          f"max|deviation| over 6 random (gamma,beta) draws = {worst1:.2e}")

    # ---- Check 2: Dicke sector is invariant under the mixer --------------
    c = warm_greedy(inst.mu, inst.sigma, K, eps=0.15)
    worst2 = 0.0
    for trial in range(4):
        gamma, beta = rng.uniform(0, 2, size=2)
        for start_name, psi0 in (("warm_dicke", warm_dicke(c, n, K)),
                                  ("uniform_dicke", uniform_dicke(n, K))):
            psi = cost_layer(psi0, inst.t_xy, gamma)
            psi = xy_ring_mixer(psi, beta, n)
            pk = p_exactly_k(psi, n, K)
            worst2 = max(worst2, abs(pk - 1.0))
    check("2. Dicke sector invariant: P(exactly K) stays 100% under the mixer",
          worst2 < 1e-10, f"max|1 - P(K)| over warm_dicke & uniform_dicke, 4 random (g,b) = {worst2:.2e}")

    # ---- Check 3: X + Dicke is a no-op ------------------------------------
    psi0 = uniform_dicke(n, K)
    t_x = inst.t_x

    def f(theta):
        from portfolio_qaoa.circuit import energy_generic
        return energy_generic(theta, psi0, t_x, 2, x_mixer)

    theta0 = np.array([0.9, 1.1, 0.4, 0.7])  # p=2, arbitrary start away from 0
    res = nelder_mead(f, theta0, max_iter=600, fatol=1e-9)
    psi_final = run_circuit_generic(res.theta, psi0, t_x, 2, x_mixer)
    probs = np.abs(psi_final) ** 2
    p_opt = float(probs[inst.s_star])
    expected_p_opt = 1.0 / comb(n, K)
    print(f"    trained theta = {np.round(res.theta, 4).tolist()}  "
          f"(betas at indices 1,3; near-zero betas = confirmed no-op)")
    check("3. X + Dicke is a no-op: P(optimum) == 1/C(16,8)",
          abs(p_opt - expected_p_opt) < 1e-6,
          f"1/C(16,8)={expected_p_opt:.6f} ({expected_p_opt*100:.4f}%), measured P(opt)={p_opt:.6f} ({p_opt*100:.4f}%)")

    # ---- Check 4: warm_dicke projection is real ---------------------------
    wd = warm_dicke(c, n, K)
    wp = warm_product(c, n)
    off_sector_wd = sum(abs(wd[s]) ** 2 for s in range(1 << n) if bin(s).count("1") != K)
    off_sector_wp = sum(abs(wp[s]) ** 2 for s in range(1 << n) if bin(s).count("1") != K)
    check("4a. warm_dicke has ZERO amplitude off the K-sector",
          off_sector_wd < 1e-12, f"off-sector probability mass = {off_sector_wd:.2e}")
    check("4b. warm_product DOES spread mass off the K-sector (projection matters)",
          off_sector_wp > 0.01, f"off-sector probability mass = {off_sector_wp:.4f} ({off_sector_wp*100:.1f}%)")

    # ---- Check 5: cost table matches Algorithm 1 on hand-picked subsets ---
    print()
    combos_to_check = [tuple(range(K)), tuple(range(n - K, n))] + [inst.ranked[0][1], inst.ranked[-1][1]]
    worst5 = 0.0
    for combo in combos_to_check:
        s = 0
        for i in combo:
            s |= 1 << i
        w = np.zeros(n)
        w[list(combo)] = 1.0 / K
        ret = inst.mu @ w
        var = w @ inst.Sigma @ w
        hand = -ret + inst.lam * np.sqrt(var)
        for name, idxs in inst.classes.items():
            wg = w[idxs].sum()
            cap, floor = inst.caps[name], inst.floors[name]
            hand += inst.P * max(0.0, wg - cap) ** 2 + inst.P * max(0.0, floor - wg) ** 2
        # NO cardinality penalty added -- xy_mode, per Algorithm 1 line 9
        diff = abs(hand - inst.t_xy[s])
        worst5 = max(worst5, diff)
        print(f"    combo={combo}  hand={hand:.6f}  t_xy={inst.t_xy[s]:.6f}  diff={diff:.2e}")
    check("5. cost table matches Algorithm 1 by hand on sample subsets (no cardinality penalty in XY mode)",
          worst5 < 1e-10, f"max diff over {len(combos_to_check)} hand-computed subsets = {worst5:.2e}")

    print(f"\n{len(FAIL)} failing / 6 checks (4 has 2 parts).")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
    print("ALL FIVE INVARIANTS HOLD on the n=16 instance.")


if __name__ == "__main__":
    main()
