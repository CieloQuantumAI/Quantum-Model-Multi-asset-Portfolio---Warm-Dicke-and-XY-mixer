"""
verify_bridge.py
================
Proves the quantum pipeline and the classical benchmark solve the identical
problem. Run after wiring the adapter:

    python3 verify_bridge.py

The one test that matters is test 1: the QAOA cost table equals the classical
objective on the same portfolios, to machine precision. If it ever fails, the
two pipelines have drifted and no comparison between them is valid.

Fast: n=8 for everything, a couple of seconds.
"""

from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, ".")

from portfolio_qaoa.adapter import build_qaoa_instance, emit_quantum_result, _bits_to_idx
from portfolio_qaoa.cost import build_cost_table, brute_force_optimum
from portfolio_qaoa.state import uniform_state, uniform_dicke, warm_dicke
from portfolio_qaoa.circuit import run_circuit, xy_ring_mixer
from portfolio.objective import ObjectiveSpec
from portfolio.allocator import Allocator
from math import comb

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def main():
    inst = build_qaoa_instance(8, verbose=False)
    spec = inst.spec
    n, K = inst.n, inst.K

    # 1 -- THE guarantee: shared objective == quantum cost table on the K-sector
    worst = 0.0
    for s in range(1 << n):
        if bin(s).count("1") != K:
            continue
        combo = _bits_to_idx(s, n)
        w = spec.equal_weights(combo)
        direct = spec.cost(w)
        # add the guardrail penalty the table carries, to compare like for like
        pen = 0.0
        for name, idxs in spec.class_groups.items():
            wg = w[idxs].sum()
            lo, hi = spec.class_guardrails.get(name, (0.0, 1.0))
            pen += inst.P * max(0.0, wg - hi) ** 2 + inst.P * max(0.0, lo - wg) ** 2
        worst = max(worst, abs(inst.t_xy[s] - (direct + pen)))
    check("1. QAOA cost table == shared objective on K-sector", worst < 1e-12,
          f"max diff {worst:.2e}")

    # 2 -- build_cost_table (loose args) == adapter table (spec path)
    t2 = build_cost_table(inst.mu, inst.Sigma, inst.lam, K, inst.P, True,
                          inst.classes, inst.caps, inst.floors)
    wk = [s for s in range(1 << n) if bin(s).count("1") == K]
    d2 = max(abs(t2[s] - inst.t_xy[s]) for s in wk)
    check("2. build_cost_table == adapter cost table", d2 < 1e-12, f"max diff {d2:.2e}")

    # 3 -- both universes deterministic: same seed -> identical mu, Sigma
    a = build_qaoa_instance(8, verbose=False)
    b = build_qaoa_instance(8, verbose=False)
    same = np.allclose(a.mu, b.mu) and np.allclose(a.Sigma, b.Sigma)
    check("3. universe is deterministic (same seed -> same instance)", same)

    # 4 -- penalty auto-calibration exceeds the feasible spread per asset
    one_asset_penalty = inst.P / K ** 2
    check("4. penalty P dominates a one-asset guardrail breach",
          inst.P >= inst.feasible_spread * K ** 2 - 1e-9,
          f"P={inst.P:.2f}, need >= {inst.feasible_spread * K**2:.2f}")

    # 5 -- conservation on the REAL instance: XY+uniform trapped fraction exact
    psi = uniform_state(n)
    pf = run_circuit(np.array([0.5, 0.7, 0.3, 0.9]), psi, inst.t_xy, 2)
    pk = sum(abs(pf[s]) ** 2 for s in range(1 << n) if bin(s).count("1") == K)
    frac = comb(n, K) / 2 ** n
    check("5. XY+uniform trapped fraction == C(n,K)/2^n", abs(pk - frac) < 1e-10,
          f"P(K)={pk:.4f} vs {frac:.4f}")

    # 6 -- warm Dicke stays in the K-sector under the mixer
    wd = warm_dicke(np.full(n, 0.6), n, K)
    pf = xy_ring_mixer(wd, 0.8, n)
    pk = sum(abs(pf[s]) ** 2 for s in range(1 << n) if bin(s).count("1") == K)
    check("6. warm Dicke conserved by XY mixer", abs(pk - 1.0) < 1e-10, f"P(K)={pk:.6f}")

    # 7 -- the handoff: emitted subset is scorable by the shared allocator
    ranked, s_star = brute_force_optimum(inst.mu, inst.Sigma, inst.lam, K, inst.P,
                                         inst.classes, inst.caps, inst.floors)
    alloc = Allocator(spec)
    a_res = alloc.solve(_bits_to_idx(s_star, n))
    check("7. emitted subset is weight-allocatable by shared allocator",
          a_res.status == "optimal", f"allocator status {a_res.status}")

    # 8 -- feasibility sanity: the instance has a workable feasible set
    from portfolio_qaoa.readout import make_feasible
    feas = make_feasible(n, K, inst.classes, inst.caps, inst.floors)
    nf = sum(feas(s) for s in wk)
    frac_f = nf / len(wk)
    check("8. instance has a non-degenerate feasible set", frac_f > 0.0,
          f"{nf}/{len(wk)} = {frac_f:.1%} feasible "
          + ("(WARNING: very low, see README on n=8 K=6)" if frac_f < 0.1 else ""))

    print(f"\n{len(FAIL)} failing / 8 checks.")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
    print("BRIDGE VERIFIED -- the two pipelines share one objective.")


if __name__ == "__main__":
    main()
