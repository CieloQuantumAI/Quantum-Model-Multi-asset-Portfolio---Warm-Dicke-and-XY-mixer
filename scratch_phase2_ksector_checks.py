"""
Phase 2 -- direct verification of the new K-sector code, beyond the test suite.

Six checks, each printed with PASS/FAIL and numbers:
  1. Exactness at K=4, n=16: dense vs K-sector trained energy + selected subset.
  2. Sector dim == C(n,4) at n in {16,24,31}, every stored state popcount==4.
  3. build_ladder_universe(36) raises a clear ValueError (not KeyError).
  4. P(exactly K) == 1.0 in the sweep's quantum_result, at a couple of n.
  5. Guardrail class-count bounds identical at n=10,20,31 (K=4 fixed caps).
  6. Warm-prior feasibility repair never leaves warm_cost == inf, at n=10..31.
"""
from __future__ import annotations

from math import comb

import numpy as np

FAILS = []


def check(label, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILS.append(label)


# ── 1. K=4, n=16 dense vs K-sector, trained energy + selected subset ────────
print("=" * 70)
print("1. Exactness at K=4, n=16: dense vs K-sector (trained, same seed)")
print("=" * 70)

from portfolio_qaoa.adapter import build_qaoa_instance, build_qaoa_instance_ksector
from portfolio_qaoa.optimize import train_parameters
from portfolio_qaoa.warmstart import warm_qp

P_FIXED = 5.0  # pin P so dense and K-sector use an identical penalty
SEED = 5
P_LAYERS = 2

inst_dense = build_qaoa_instance(16, K=4, P=P_FIXED, verbose=False)
inst_ks, backend, t_ks, H = build_qaoa_instance_ksector(16, K=4, P=P_FIXED, verbose=False)

# same warm prior -> same warm Dicke state (dense build vs sector-native build)
sig = np.sqrt(np.diag(inst_dense.Sigma))
c = warm_qp(inst_dense.mu, inst_dense.Sigma, inst_dense.lam, 4, eps=0.05)

from portfolio_qaoa.state import warm_dicke
from portfolio_qaoa.circuit import energy as energy_dense

psi0_dense = warm_dicke(c, 16, 4)
psi0_ks = H["warm_dicke"](c)

# cross-check: dense warm state projected onto the sector == sector-native warm state
proj = backend.from_dense(psi0_dense)
warm_diff = float(np.max(np.abs(proj - psi0_ks)))
check("1a. warm Dicke state: dense-projected-to-sector == sector-native", warm_diff < 1e-10,
      f"max diff {warm_diff:.2e}")

tr_dense = train_parameters(psi0_dense, inst_dense.t_xy, P_LAYERS, R=8, seed=SEED)
energy_fn_ks = lambda theta: H["energy"](theta, psi0_ks, P_LAYERS)
tr_ks = train_parameters(psi0_ks, t_ks, P_LAYERS, R=8, seed=SEED, energy_fn=energy_fn_ks)

energy_diff = abs(tr_dense.energy - tr_ks.energy)
check("1b. trained energy matches", energy_diff < 1e-10,
      f"dense={tr_dense.energy:.12f} ksector={tr_ks.energy:.12f} diff={energy_diff:.2e}")

# selected subset: best feasible sample from each, at the trained theta
from portfolio_qaoa.readout import make_feasible

classes, caps, floors = inst_dense.classes, inst_dense.caps, inst_dense.floors
feasible = make_feasible(16, 4, classes, caps, floors)

psi_dense_final = np.zeros(1, dtype=complex)
from portfolio_qaoa.circuit import run_circuit as run_circuit_dense
psi_dense_final = run_circuit_dense(tr_dense.theta, psi0_dense, inst_dense.t_xy, P_LAYERS)
psi_ks_final = backend.run_circuit(tr_ks.theta, psi0_ks, t_ks, P_LAYERS)

rng1 = np.random.default_rng(SEED)
rng2 = np.random.default_rng(SEED)
M = 2000
probs_dense = np.abs(psi_dense_final) ** 2
probs_dense /= probs_dense.sum()
samples_dense = rng1.choice(len(psi_dense_final), size=M, p=probs_dense)
kept_dense = [int(s) for s in samples_dense if feasible(int(s))]
best_dense = min(kept_dense, key=lambda s: inst_dense.t_xy[s]) if kept_dense else inst_dense.s_star

samples_ks = H["sample"](psi_ks_final, M, rng2)
kept_ks = [int(s) for s in samples_ks if feasible(int(s))]
pos = {int(s): i for i, s in enumerate(backend.states)}
best_ks = min(kept_ks, key=lambda s: t_ks[pos[s]]) if kept_ks else inst_ks.s_star

subset_dense = sorted(q for q in range(16) if (best_dense >> q) & 1)
subset_ks = sorted(q for q in range(16) if (best_ks >> q) & 1)
check("1c. selected subset agrees", subset_dense == subset_ks,
      f"dense={subset_dense} ksector={subset_ks}")


# ── 2. sector size C(n,4), popcount check ───────────────────────────────────
print()
print("=" * 70)
print("2. Sector size == C(n,4), every stored state popcount==4")
print("=" * 70)
from portfolio_qaoa.ksector import KSectorBackend

for n, expected in [(16, 1820), (24, 10626), (31, 31465)]:
    be = KSectorBackend(n, 4)
    popcounts = np.array([bin(int(s)).count("1") for s in be.states])
    ok_dim = be.dim == expected == comb(n, 4)
    ok_pop = bool(np.all(popcounts == 4))
    check(f"2. n={n}: dim == C({n},4) == {expected}", ok_dim, f"dim={be.dim}")
    check(f"2. n={n}: every state popcount==4", ok_pop,
          f"unique popcounts = {sorted(set(popcounts.tolist()))}")


# ── 3. n>31 guard raises a clear ValueError ─────────────────────────────────
print()
print("=" * 70)
print("3. build_ladder_universe(36) raises a clear ValueError")
print("=" * 70)
from portfolio_qaoa.sweep_config import build_ladder_universe

try:
    build_ladder_universe(36, K=4)
    check("3. raises ValueError for n=36", False, "no exception raised")
except ValueError as e:
    msg = str(e)
    is_clear = "31" in msg and "ceiling" in msg.lower()
    check("3. raises ValueError for n=36 (clear message)", is_clear, msg)
except Exception as e:
    check("3. raises ValueError for n=36", False, f"wrong exception type: {type(e).__name__}: {e}")


# ── 4. P(exactly K) structural in the sweep's quantum_result ────────────────
print()
print("=" * 70)
print("4. P(exactly K) == 1.0 (structural) in quantum_result, few n")
print("=" * 70)
from portfolio_qaoa.sweep_n import quantum_result

for n in [16, 24, 31]:
    subset, w, metrics = quantum_result(n, 4, 1.2, "qp", 0.05, 2, 4, 500, 5)
    pek = metrics["p_exactly_K"]
    check(f"4. n={n}: P(exactly K) == 1.0", abs(pek - 1.0) < 1e-12, f"p_exactly_K={pek}")


# ── 5. guardrail class-count bounds identical across n ──────────────────────
print()
print("=" * 70)
print("5. Guardrail class-count bounds identical at n=10,20,31 (K=4 fixed)")
print("=" * 70)
from portfolio_qaoa.sweep_config import build_ladder_spec

bounds_by_n = {}
for n in [10, 20, 31]:
    spec = build_ladder_spec(n, K=4)
    bounds_by_n[n] = dict(spec.class_count_bounds)
    print(f"  n={n}: class_count_bounds = {bounds_by_n[n]}")

ref = bounds_by_n[10]
all_same = all(bounds_by_n[n] == ref for n in (20, 31))
check("5. class_count_bounds identical across n=10,20,31", all_same)


# ── 6. warm-prior feasibility repair never yields inf ───────────────────────
print()
print("=" * 70)
print("6. Warm-prior feasibility repair: never inf, across full ladder")
print("=" * 70)
from portfolio_qaoa.sweep_config import LADDER
from portfolio_qaoa.sweep_n import warm_prior_result
from portfolio.allocator import Allocator

any_inf = False
for n in LADDER:
    spec = build_ladder_spec(n, K=4)
    alloc = Allocator(spec)
    subset, cost, status = warm_prior_result(spec, alloc, "qp", 0.05)
    is_inf = not np.isfinite(cost)
    any_inf = any_inf or is_inf
    print(f"  n={n:>3}: warm_cost={cost:.6f} status={status} subset={subset}"
          + ("  <-- INF" if is_inf else ""))

check("6. warm prior never inf across the ladder", not any_inf)


# ── summary ──────────────────────────────────────────────────────────────────
print()
print("=" * 70)
if FAILS:
    print(f"{len(FAILS)} FAILING CHECK(S):")
    for f in FAILS:
        print(f"  - {f}")
else:
    print("ALL PHASE-2 CHECKS PASSED")
print("=" * 70)
