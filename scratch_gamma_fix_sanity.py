"""
Sanity + decisive no-op test for the gamma-scale and yardstick fixes.

A. n=16, K=4, p=2, R=16: trained |beta| and P(optimum), OLD gamma-init vs NEW.
   Expect: old |beta| ~0.2 and P(opt) ~1%; new |beta| >~ 1 and P(opt) higher.
B. Total-variation distance from the warm start to the trained state (old vs new).
   Expect: old ~0.157 (circuit barely moves the state); new much larger.
C. THE DECISIVE TEST: raw warm-Dicke readout (no circuit) vs trained-circuit
   readout, across the ladder. If they agree everywhere, the circuit is still a
   no-op and the fix failed.
"""
from __future__ import annotations

import numpy as np

from portfolio_qaoa.adapter import build_qaoa_instance_ksector
from portfolio_qaoa.optimize import train_parameters
from portfolio_qaoa.sweep_config import build_ladder_universe
from portfolio_qaoa.warmstart import warm_qp

N, K, P_LAYERS, R, SEED = 16, 4, 2, 16, 5


def old_style_train(psi0, t_ks, p, R, seed, energy_fn):
    """Reproduce the PRE-FIX init: all of theta ~ Uniform(0,2)^(2p)."""
    from portfolio_qaoa.optimize import nelder_mead, TrainResult
    rng = np.random.default_rng(seed)
    best, per_restart, total = None, [], 0
    for _ in range(R):
        theta0 = rng.uniform(0.0, 2.0, size=2 * p)
        res = nelder_mead(energy_fn, theta0, max_iter=600, fatol=1e-9)
        total += res.n_evals
        per_restart.append(res)
        if best is None or res.value < best.value:
            best = res
    return TrainResult(theta=best.theta, energy=best.value, n_evals=total,
                       R=R, per_restart=per_restart)


def build(n):
    inst, backend, t_ks, H = build_qaoa_instance_ksector(
        n, K=K, universe_builder=lambda nn, KK: build_ladder_universe(nn, K=K),
        verbose=False)
    c = warm_qp(inst.mu, inst.Sigma, inst.lam, K, eps=0.05)
    psi0 = H["warm_dicke"](c)
    return inst, backend, t_ks, H, psi0


print("=" * 74)
print(f"A/B. n={N} K={K} p={P_LAYERS} R={R} seed={SEED}: OLD vs NEW gamma init")
print("=" * 74)

inst, backend, t_ks, H, psi0 = build(N)
energy_fn = lambda th: H["energy"](th, psi0, P_LAYERS)
pos = {int(s): i for i, s in enumerate(backend.states)}
opt_i = pos[int(inst.s_star)]

rows = []
for label, tr in [
    ("OLD  Uniform(0,2)^2p", old_style_train(psi0, t_ks, P_LAYERS, R, SEED, energy_fn)),
    ("NEW  gamma log-U[1,3000], beta U(0,pi)",
     train_parameters(psi0, t_ks, P_LAYERS, R=R, seed=SEED, energy_fn=energy_fn)),
]:
    psi = backend.run_circuit(tr.theta, psi0, t_ks, P_LAYERS)
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    p0 = np.abs(psi0) ** 2
    p0 /= p0.sum()
    tvd = 0.5 * float(np.sum(np.abs(probs - p0)))
    gammas = tr.theta[0::2]
    betas = tr.theta[1::2]
    rows.append((label, gammas, betas, float(np.max(np.abs(betas))),
                 float(probs[opt_i]), tvd, tr.energy))

for label, g, b, bmax, popt, tvd, en in rows:
    print(f"\n{label}")
    print(f"  trained gamma      = {np.array2string(g, precision=2)}")
    print(f"  trained beta       = {np.array2string(b, precision=4)}")
    print(f"  max|beta|          = {bmax:.4f}   (want >~ 1, no-op is ~0.2)")
    print(f"  P(equal-wt optimum)= {popt*100:.2f}%  (old was ~1%)")
    print(f"  TVD(warm -> trained) = {tvd:.4f}   (no-op was ~0.157)")
    print(f"  trained energy     = {en:.10f}")

print()
print("=" * 74)
print("C. DECISIVE NO-OP TEST: raw warm-Dicke readout (no circuit) vs trained")
print("=" * 74)
from portfolio_qaoa.sweep_n import quantum_result

LADDER = [10, 12, 14, 16, 18, 20, 24, 28, 31]
n_same = 0
print(f"{'n':>3} {'raw warm-start pick':>26} {'trained-circuit pick':>26} {'same?':>7}")
for n in LADDER:
    sub_raw, w_raw, m_raw = quantum_result(n, K, 1.2, "qp", 0.05, P_LAYERS, R,
                                           2000, SEED, skip_circuit=True)
    sub_tr, w_tr, m_tr = quantum_result(n, K, 1.2, "qp", 0.05, P_LAYERS, R,
                                        2000, SEED)
    same = sub_raw == sub_tr
    n_same += same
    print(f"{n:>3} {str(sub_raw):>26} {str(sub_tr):>26} {'YES' if same else 'no':>7}")

print()
if n_same == len(LADDER):
    print(f"VERDICT: raw warm start and trained circuit agree at ALL {len(LADDER)} n.")
    print("         The circuit is STILL A NO-OP -- the fix did NOT work.")
else:
    print(f"VERDICT: they differ at {len(LADDER)-n_same} of {len(LADDER)} n values.")
    print("         The circuit is now doing something the warm start alone does not.")
