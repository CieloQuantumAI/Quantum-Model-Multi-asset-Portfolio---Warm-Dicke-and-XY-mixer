"""Part 2 -- exercise the new constraint terms (transaction costs,
diversification, liquidity) on the REAL n=16 universe. Ad hoc validation
script, not part of the permanent test suites.
"""
import numpy as np

from data.universe_loader import load_universe
from portfolio.objective import ObjectiveSpec, turnover
from portfolio.allocator import Allocator
from classical.exact import enumerate_feasible
from classical.compare import run_benchmark

FAIL = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


# ── (a) real n=16 universe ──────────────────────────────────────────────────
u = load_universe(16)
print(f"\nloaded universe n={u['n_assets']} K={u['K']} tickers={u['tickers'][:3]}...")

# ── (b) from_universe populates liquidity automatically ────────────────────
spec = ObjectiveSpec.from_universe(u, lam=1.2)
check("spec.liquidity populated (not None)", spec.liquidity is not None)
if spec.liquidity is not None:
    print(f"  liquidity[:16] = {np.round(spec.liquidity, 4).tolist()}")
    print(f"  liquidity range = [{spec.liquidity.min():.4f}, {spec.liquidity.max():.4f}], "
          f"mean = {spec.liquidity.mean():.4f}")

# ── (c) pick a real feasible K=8 subset ─────────────────────────────────────
feasible, total = enumerate_feasible(spec, prefilter="none")
print(f"\nenumerate_feasible: {len(feasible):,} feasible / {total:,} total K={spec.K} subsets")
subset = feasible[0]
print(f"  chosen subset = {subset} -> tickers {[spec.tickers[i] for i in subset]}")

w_eq = spec.equal_weights(subset)
pl = spec.portfolio_liquidity(w_eq)
check("portfolio_liquidity(w) is a sane number in [0,1]", 0.0 <= pl <= 1.0, f"pl={pl:.6f}")
print(f"  equal-weight portfolio_liquidity on this subset = {pl:.6f}")

min_liq_above = pl + 0.05
spec_liq = spec.with_(min_liquidity=min_liq_above)
feas = spec_liq.feasible_subset(subset)
check("feasible_subset(...) is False once min_liquidity is set above actual liquidity",
      feas is False, f"min_liquidity={min_liq_above:.6f}, feasible_subset={feas}")

errs = spec_liq.check_weights(w_eq, subset)
liq_errs = [e for e in errs if "liquidity" in e]
check("check_weights reports a liquidity violation", len(liq_errs) > 0, f"errs={errs}")

# ── (d) div_lambda lowers concentration ─────────────────────────────────────
spec_div0 = spec.with_(div_lambda=0.0)
spec_div2 = spec.with_(div_lambda=2.0)
alloc_div0 = Allocator(spec_div0)
alloc_div2 = Allocator(spec_div2)
a0 = alloc_div0.solve(subset)
a2 = alloc_div2.solve(subset)
check("both div_lambda solves are optimal", a0.ok and a2.ok, f"status0={a0.status} status2={a2.status}")
conc0 = float(a0.weights @ a0.weights)
conc2 = float(a2.weights @ a2.weights)
check("div_lambda=2.0 concentration < div_lambda=0.0 concentration",
      conc2 < conc0, f"conc(div=0)={conc0:.6f} conc(div=2.0)={conc2:.6f}")
print(f"\n  sum(w^2): div_lambda=0.0 -> {conc0:.6f}   div_lambda=2.0 -> {conc2:.6f}")
print(f"  weights (div=0.0)  = {np.round(a0.weights[list(subset)], 4).tolist()}")
print(f"  weights (div=2.0)  = {np.round(a2.weights[list(subset)], 4).tolist()}")

# ── (e) tx_cost_bps pulls turnover toward w_prev ────────────────────────────
# NOTE: a mild mu perturbation (scale=0.01) turned out to leave the
# unconstrained optimum pinned at the same per-asset weight caps regardless of
# tx_cost_bps -- the two solves were byte-identical and the "turnover
# decreased" signal was 1e-8 floating point noise, not a real effect. Using a
# larger, subset-scoped perturbation (scale=0.08, on the held assets only) so
# the solver actually has room to trade off tx cost against the perturbed mu.
w_prev = spec.equal_weights(subset)
rng = np.random.default_rng(0)
mu_perturbed = spec.mu.copy()
mu_perturbed[list(subset)] += rng.normal(scale=0.08, size=len(subset))
spec_perturbed = spec.with_(mu=mu_perturbed)

spec_blind = spec_perturbed.with_(w_prev=None, tx_cost_bps=0.0)
spec_aware = spec_perturbed.with_(w_prev=w_prev, tx_cost_bps=200.0)

alloc_blind = Allocator(spec_blind)
alloc_aware = Allocator(spec_aware)
a_blind = alloc_blind.solve(subset)
a_aware = alloc_aware.solve(subset)
check("both tx-cost solves are optimal", a_blind.ok and a_aware.ok,
      f"status_blind={a_blind.status} status_aware={a_aware.status}")

t_blind = turnover(a_blind.weights, w_prev)
t_aware = turnover(a_aware.weights, w_prev)
check("tx-cost-aware turnover < tx-cost-blind turnover", t_aware < t_blind - 1e-6,
      f"turnover_blind={t_blind:.6f} turnover_aware={t_aware:.6f}")
print(f"\n  weights (blind) = {np.round(a_blind.weights[list(subset)], 4).tolist()}")
print(f"  weights (aware) = {np.round(a_aware.weights[list(subset)], 4).tolist()}")
print(f"  turnover vs w_prev: blind (tx_cost_bps=0) -> {t_blind:.6f}   "
      f"aware (tx_cost_bps=200) -> {t_aware:.6f}")

# ── (f) run_benchmark unaffected by defaults ────────────────────────────────
print("\nrunning classical.compare.run_benchmark(n_assets=16) with defaults...")
result = run_benchmark(n_assets=16, verbose=False)
check("run_benchmark runs cleanly end-to-end with defaults", result is not None)
cards = result.get("cards") or result.get("scorecards")
if cards is not None:
    print(f"  run_benchmark returned {len(cards)} scorecards")

print(f"\n{'0 failing' if not FAIL else f'{len(FAIL)} FAILING: ' + ', '.join(FAIL)} / checks total")
if FAIL:
    raise SystemExit(1)
print("ALL CHECKS PASSED")
