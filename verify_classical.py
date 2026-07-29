"""
verify_classical.py
===================
Run before trusting any benchmark number:

    python3 verify_classical.py            # fast tests, n=8
    python3 verify_classical.py --full     # adds the n=16 exhaustive checks

Test 1 is the important one. It is the guard against the failure that made the
original benchmark invalid: the classical suite and the quantum cost table
drifting into different objectives.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import traceback

import numpy as np

sys.path.insert(0, ".")

from classical.exact import enumerate_feasible, exact_optimum
from classical.heuristics import (Budget, greedy_forward, relax_and_round,
                                  simulated_annealing, two_swap_local_search)
from classical.naive import one_over_n, unconstrained_optimum
from data.universe_loader import load_universe
from portfolio.allocator import OPTIMAL, Allocator
from portfolio.metrics import (annualised, cumulative_wealth, log_returns,
                               max_drawdown, portfolio_log_returns, turnover)
from portfolio.objective import ObjectiveSpec, RiskMode, calibrate_variance_lambda

PASS, FAIL = [], []


def check(name, fn):
    try:
        msg = fn()
        PASS.append(name)
        print(f"  PASS  {name}" + (f"  ({msg})" if msg else ""))
    except AssertionError as e:
        FAIL.append((name, str(e)))
        print(f"  FAIL  {name}\n        {e}")
    except Exception as e:
        FAIL.append((name, f"{type(e).__name__}: {e}"))
        print(f"  ERROR {name}\n        {traceback.format_exc(limit=2)}")


def build(n=16, lam=1.2):
    u = load_universe(n, n_days=756, seed=42)
    return u, ObjectiveSpec.from_universe(u, lam=lam)


# ── 1. the shared-objective guarantee ───────────────────────────────────────

def t1_shared_objective(spec):
    """
    The continuous objective and the QAOA equal-weight cost table must agree
    exactly on equal-weight portfolios. If they diverge, the two halves of the
    hybrid pipeline are optimizing different things.
    """
    t = spec.equal_weight_cost_table(xy_mode=True, penalty=0.0)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(1000):
        sub = tuple(sorted(rng.choice(spec.n, spec.K, replace=False).tolist()))
        s = sum(1 << i for i in sub)
        direct = spec.cost(spec.equal_weights(sub))
        worst = max(worst, abs(t[s] - direct))
    assert worst < 1e-12, f"cost table vs objective differ by {worst:.3e}"
    return f"max |diff| = {worst:.2e} over 1000 portfolios"


def t1b_selection_is_cost_not_sharpe(spec):
    """
    Regression test for the original bug. Selecting by max Sharpe and selecting
    by min cost give different answers; this asserts they are different so that
    nobody 'simplifies' the code back to Sharpe selection.
    """
    alloc = Allocator(spec)
    feas, _ = enumerate_feasible(spec)
    rows = []
    for sub in feas:
        a = alloc.solve(sub)
        if a.ok:
            rows.append((sub, a.cost, spec.sharpe(a.weights)))
    assert rows, "no feasible subsets"
    by_cost = min(rows, key=lambda r: r[1])[0]
    by_sharpe = max(rows, key=lambda r: r[2])[0]
    assert by_cost != by_sharpe, (
        "cost and Sharpe selection agree on this instance; the regression test "
        "cannot detect a reintroduced Sharpe selection here")
    return f"cost picks {by_cost}, Sharpe picks {by_sharpe} — correctly different"


# ── 2. allocator correctness ────────────────────────────────────────────────

def t2_allocator_feasible(spec):
    alloc = Allocator(spec)
    feas, _ = enumerate_feasible(spec)
    rng = np.random.default_rng(1)
    checked = 0
    for sub in [feas[i] for i in rng.choice(len(feas), min(60, len(feas)), replace=False)]:
        a = alloc.solve(sub)
        if a.status != OPTIMAL:
            continue
        errs = spec.check_weights(a.weights, sub, tol=1e-6)
        assert not errs, f"{sub}: {errs}"
        checked += 1
    assert checked > 0, "no subsets solved"
    return f"{checked} allocations satisfy every constraint"


def t3_no_worse_than_equal_weight(spec):
    """Where equal weighting is feasible, the optimiser must match or beat it."""
    alloc = Allocator(spec)
    feas, _ = enumerate_feasible(spec)
    n_cmp = 0
    for sub in feas[:200]:
        eq = alloc.solve_equal_weight(sub)
        if eq.status != OPTIMAL:
            continue
        a = alloc.solve(sub)
        if a.status != OPTIMAL:
            continue
        assert a.cost <= eq.cost + 1e-9, f"{sub}: optimised {a.cost} > equal {eq.cost}"
        n_cmp += 1
    return f"{n_cmp} subsets where equal weighting is feasible"


def t4_no_silent_skips(spec):
    """Every solve is accounted for in exactly one status bucket."""
    alloc = Allocator(spec)
    feas, _ = enumerate_feasible(spec)
    for sub in feas[:50]:
        alloc.solve(sub, use_memo=False)
    total = sum(alloc.status_counts.values())
    assert total == alloc.n_solves, f"{total} statuses vs {alloc.n_solves} solves"
    return f"{alloc.n_solves} solves, statuses {alloc.status_counts}"


# ── 5. heuristics never beat ground truth ───────────────────────────────────

def t5_heuristics_bounded_by_exact(spec):
    ex = exact_optimum(spec, verbose=False)
    out = []
    for fn, kw in ((greedy_forward, {}), (relax_and_round, {}),
                   (two_swap_local_search, dict(restarts=50, seed=5)),
                   (simulated_annealing, dict(seed=5))):
        r = fn(spec, Allocator(spec), Budget(max_solves=1500), **kw)
        if r.weights is None:
            continue
        assert r.cost >= ex.best_cost - 1e-9, (
            f"{r.method} found {r.cost:.9f} < exact {ex.best_cost:.9f} — "
            f"the ground truth or the constraint set is wrong")
        out.append(f"{r.method.split('_')[0]}={r.cost/ex.best_cost:.4f}")
    return "approx ratios " + " ".join(out)


def t6_exact_matches_handrolled(spec):
    """Independent exhaustive search, no shared code path beyond the allocator."""
    alloc = Allocator(spec)
    best_c, best_s = np.inf, None
    for sub in itertools.combinations(range(spec.n), spec.K):
        if not spec.feasible_subset(sub):
            continue
        a = alloc.solve(sub)
        if a.status == OPTIMAL and a.cost < best_c:
            best_c, best_s = a.cost, sub
    ex = exact_optimum(spec, verbose=False)
    assert abs(best_c - ex.best_cost) < 1e-9, f"{best_c} vs {ex.best_cost}"
    return f"optimum {best_c:.6f} confirmed independently"


# ── 7. the compounding bug ──────────────────────────────────────────────────

def t7_log_return_compounding(u):
    """
    exp(cumsum(r)) must reproduce the actual price ratio exactly, and the old
    (1 + r).cumprod() form must NOT. This is the regression test for the bug
    that understated growth by 6.7%.
    """
    p = u["price_history"]
    lr = log_returns(p)["QQQ"] if "QQQ" in p.columns else log_returns(p).iloc[:, 0]
    col = "QQQ" if "QQQ" in p.columns else p.columns[0]
    correct = float(cumulative_wealth(lr).iloc[-1])
    actual = float(p[col].iloc[-1] / p[col].iloc[0])
    wrong = float((1 + lr).cumprod().iloc[-1])
    assert abs(correct - actual) < 1e-9, f"exp(cumsum) {correct} != price ratio {actual}"
    assert abs(wrong - actual) > 1e-4, "the buggy form accidentally agrees; test is inert"
    return f"correct {correct:.4f} == actual {actual:.4f}; buggy form {wrong:.4f}"


def t8_drawdown_and_annualisation(u, spec):
    lr = log_returns(u["price_history"])
    w = np.ones(spec.n) / spec.n
    pr = portfolio_log_returns(lr, w)
    dd = max_drawdown(pr)
    ann = annualised(pr)
    assert -1.0 < dd <= 0.0, f"drawdown out of range: {dd}"
    assert np.isfinite(ann["return"]) and ann["volatility"] > 0
    return f"1/N drawdown {dd:.2%}, vol {ann['volatility']:.2%}"


# ── 9. guardrails, PSD, reproducibility ─────────────────────────────────────

def t9_guardrails_enforced(spec):
    """
    Guardrails are WEIGHT constraints, so check them on the allocated weights.
    Do not assert count feasibility here: under continuous weights a subset can
    hold 4 equity assets and still satisfy Equity <= 65% by weighting them
    lightly. Count feasibility is exact only under equal weighting.
    """
    ex = exact_optimum(spec, verbose=False)
    alloc = Allocator(spec)
    for sub in ex.subsets[:300]:
        a = alloc.solve(sub)
        assert a.status == OPTIMAL, f"{sub} in the ranking but allocator says {a.status}"
        errs = spec.check_weights(a.weights, sub, tol=1e-6)
        assert not errs, f"{sub} violates: {errs}"
    cw = spec.class_weights(ex.best_weights)
    for c, v in cw.items():
        lo, hi = spec.class_guardrails.get(c, (0, 1))
        assert lo - 1e-6 <= v <= hi + 1e-6, f"{c} weight {v} outside [{lo},{hi}]"
    return " ".join(f"{c[:4]}={v:.0%}" for c, v in cw.items())


def t10_covariance_psd():
    msgs = []
    for n in (8, 16, 25, 31):
        u = load_universe(n, n_days=60)
        S = np.asarray(u["cov_matrix"])
        assert np.allclose(S, S.T), f"n={n}: not symmetric"
        e = float(np.linalg.eigvalsh(S).min())
        assert e >= -1e-10, f"n={n}: min eigenvalue {e}"
        msgs.append(f"n={n}:{e:.1e}")
    return " ".join(msgs)


def t11_reproducible(spec):
    a = simulated_annealing(spec, Allocator(spec), Budget(max_solves=600), seed=7)
    b = simulated_annealing(spec, Allocator(spec), Budget(max_solves=600), seed=7)
    assert a.subset == b.subset and abs(a.cost - b.cost) < 1e-12, "SA is not reproducible"
    return f"same seed -> same subset {a.subset}"


def t12_variance_calibration(spec):
    """The volatility -> variance switch, with the Kendall-tau the spec mandates."""
    feas, _ = enumerate_feasible(spec)
    rep = calibrate_variance_lambda(spec, feas[:2000])
    assert rep["tau_all"] > 0.5, f"variance form barely preserves ranking: {rep}"
    return (f"lambda_tilde={rep['lam_tilde']:.2f} tau_all={rep['tau_all']:.3f} "
            f"tau_top={rep['tau_top']:.3f} same_argmin={rep['same_argmin']}")


def t13_naive_flags(spec):
    r = one_over_n(spec)
    assert not r.respects_cardinality, "1/N must be flagged as ignoring cardinality"
    ub = unconstrained_optimum(spec)
    ex = exact_optimum(spec, verbose=False)
    assert ub.cost <= ex.best_cost + 1e-9, "unconstrained must bound the K-constrained optimum"
    return f"unconstrained {ub.cost:.6f} <= exact {ex.best_cost:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also run n=16 exhaustive checks")
    args = ap.parse_args()

    print("=" * 72)
    print("VERIFY CLASSICAL BENCHMARK")
    print("=" * 72)

    u, spec = build(16)
    print(f"\n[n={spec.n} K={spec.K}]  core checks")
    check("1  shared objective: cost table == continuous objective", lambda: t1_shared_objective(spec))
    check("1b regression: cost selection differs from Sharpe selection", lambda: t1b_selection_is_cost_not_sharpe(spec))
    check("2  allocator returns feasible weights", lambda: t2_allocator_feasible(spec))
    check("3  optimised weights never worse than equal weights", lambda: t3_no_worse_than_equal_weight(spec))
    check("4  no silent skips: every solve has a status", lambda: t4_no_silent_skips(spec))
    check("5  heuristics never beat ground truth", lambda: t5_heuristics_bounded_by_exact(spec))
    check("6  exact matches an independent exhaustive search", lambda: t6_exact_matches_handrolled(spec))
    check("7  log-return compounding matches actual prices", lambda: t7_log_return_compounding(u))
    check("8  drawdown and annualisation sane", lambda: t8_drawdown_and_annualisation(u, spec))
    check("9  guardrails enforced on the optimum", lambda: t9_guardrails_enforced(spec))
    check("10 covariance symmetric and PSD, all universes", t10_covariance_psd)
    check("11 stochastic methods reproducible from a seed", lambda: t11_reproducible(spec))
    check("12 variance-form lambda calibration + Kendall tau", lambda: t12_variance_calibration(spec))
    check("13 naive baselines carry honest flags", lambda: t13_naive_flags(spec))

    if args.full:
        u16, spec16 = build(8)
        print(f"\n[n={spec16.n} K={spec16.K}]  small-universe cross-check")
        check("1  shared objective (small)", lambda: t1_shared_objective(spec16))
        check("5  heuristics bounded by exact (small)", lambda: t5_heuristics_bounded_by_exact(spec16))
        check("9  guardrails on the small optimum", lambda: t9_guardrails_enforced(spec16))
        check("12 variance calibration (small)", lambda: t12_variance_calibration(spec16))

    print("\n" + "=" * 72)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    for name, err in FAIL:
        print(f"  FAILED: {name}\n          {err}")
    print("=" * 72)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
