"""
verify_csv_loader.py
=====================
End-to-end test for data.universe_loader.load_universe_from_csv() -- the
"bring your own data" CSV path added for judges to upload their own price
data through the Streamlit demo (app.py).

Covers:
  1. THE HAPPY PATH, in full: a real ~100x8 price CSV (sliced from this
     repo's own synthetic_data_16 generator, not fabricated) through
     load_universe_from_csv() -> ObjectiveSpec -> the classical benchmark
     -> a small QAOA instance. Confirms sane, non-crashing output end to
     end, not just that the loader function alone returns.
  2. Every validation path load_universe_from_csv() documents: a scattered
     missing value (warns + drops the row -- NOT an error, per that
     function's own documented behavior, as long as enough data remains),
     missing values that collapse the surviving rows below the 60-row
     minimum (a hard error even though the trigger is "just" missing
     values), a constant column (warns + drops it), too few rows outright
     (hard error), a non-numeric cell (hard error), a non-positive price
     (hard error), and too few surviving asset columns (hard error).

Run:
    python verify_csv_loader.py
"""
from __future__ import annotations

import io
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from classical.compare import run_benchmark
from data.synthetic_data_16 import generate_asset_universe
from data.universe_loader import load_universe_from_csv
from portfolio.objective import ObjectiveSpec
from portfolio_qaoa.run import build_instance, run_row

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def _base_prices() -> pd.DataFrame:
    """A real ~100x8 slice of synthetic_data_16's price history -- not
    fabricated data, the same generator the built-in n=8/16 universes use."""
    u = generate_asset_universe(n_days=150, seed=11)
    return u["price_history"].iloc[:100, :8].copy()


def _csv_bytes(df: pd.DataFrame) -> io.BytesIO:
    buf = io.StringIO()
    df.to_csv(buf)
    return io.BytesIO(buf.getvalue().encode("utf-8"))


# ─────────────────────────────────────────────────────────────
# 1. HAPPY PATH: full pipeline, not just the loader in isolation
# ─────────────────────────────────────────────────────────────

def test_happy_path():
    print("\n=== 1. Happy path: real CSV -> loader -> ObjectiveSpec -> classical benchmark -> QAOA ===")
    prices = _base_prices()
    u = load_universe_from_csv(_csv_bytes(prices), K=5)

    expected_keys = {
        "n_assets", "K", "tickers", "mu", "sigma", "cov_matrix", "corr_matrix",
        "liquidity", "metadata", "asset_class_map", "class_groups",
        "class_guardrails", "class_count_bounds", "equity_indices",
        "fixed_indices", "weight_bounds", "sector_map", "sector_limits",
        "price_history", "volumes", "min_eigenvalue", "sim_cost",
        "min_feasible_K", "feasible", "config",
    }
    missing = expected_keys - u.keys()
    check("1a. returned dict has every load_universe() schema key",
          not missing, f"missing: {missing}")
    check("1b. n_assets == 8 (all columns usable)", u["n_assets"] == 8, f"got {u['n_assets']}")
    check("1c. K == 5 (as requested)", u["K"] == 5, f"got {u['K']}")
    check("1d. mu has no NaN/inf", bool(np.all(np.isfinite(u["mu"]))))
    check("1e. cov_matrix is symmetric", bool(np.allclose(u["cov_matrix"], u["cov_matrix"].T)))
    eigs = np.linalg.eigvalsh(u["cov_matrix"])
    check("1f. cov_matrix is PSD", eigs.min() >= -1e-9, f"min eig={eigs.min():.3e}")
    check("1g. liquidity is None (confirmed handled gracefully downstream in Part 0/3)",
          u["liquidity"] is None)
    check("1h. no load_notes on this clean CSV", u["load_notes"] == [], f"got {u['load_notes']}")

    spec = ObjectiveSpec.from_universe(u, lam=1.2)
    check("1i. ObjectiveSpec builds with the right n/K", spec.n == 8 and spec.K == 5)
    w = spec.equal_weights(list(range(spec.K)))
    c = spec.cost(w)
    check("1j. spec.cost() returns a finite number", np.isfinite(c), f"cost={c}")

    res = run_benchmark(n_assets=u["n_assets"], K=u["K"], lam=1.2, budget=2000,
                        verbose=False, universe=u, cache=False)
    exact_cost = res["exact"].best_cost
    check("1k. classical benchmark runs, exact optimum is finite",
          np.isfinite(exact_cost), f"exact_cost={exact_cost}")
    check("1l. benchmark scorecards non-empty", len(res["cards"]) > 0, f"{len(res['cards'])} cards")

    inst = build_instance(n_assets=u["n_assets"], K=None, lam=1.2, pen="auto",
                          prior="qp", eps=0.05, verbose=False, universe=u)
    m = run_row(inst, "XY", "warm_dicke", p=2, shots=500)
    check("1m. QAOA training runs, p_optimum in [0,1]",
          0.0 <= m["p_optimum"] <= 1.0, f"p_optimum={m['p_optimum']}")
    check("1n. QAOA readout found a feasible sample", m["polished"].s_star is not None)

    print(f"    -> tickers={u['tickers']}")
    print(f"    -> exact optimum cost={exact_cost:.6f}, QAOA p_optimum={m['p_optimum']:.3f}")


# ─────────────────────────────────────────────────────────────
# 2. Validation paths
# ─────────────────────────────────────────────────────────────

def test_missing_value_warns_not_errors():
    print("\n=== 2. A CSV with ONE missing value: should WARN + drop the row, NOT error ===")
    prices = _base_prices()
    prices.iloc[10, 2] = np.nan  # one blank cell, plenty of rows remain either way
    n_before = len(prices)
    try:
        u = load_universe_from_csv(_csv_bytes(prices), K=5)
        check("2a. loader succeeds (does not raise) for one scattered missing value", True)
        check("2b. a note reports exactly one row dropped",
              any("Dropped 1 of" in n for n in u["load_notes"]), f"load_notes={u['load_notes']}")
        check("2c. n_assets unaffected (a row, not a column, was dropped)", u["n_assets"] == 8)
        check("2d. row count reduced by exactly 1",
              u["config"]["n_days"] == n_before - 1,
              f"expected {n_before - 1}, got {u['config']['n_days']}")
    except Exception as e:
        check("2a. loader succeeds (does not raise) for one scattered missing value", False,
              f"raised {type(e).__name__}: {e}")


def test_missing_values_collapse_below_minimum():
    print("\n=== 2b. Missing values that push surviving rows below the 60-row minimum: SHOULD error ===")
    prices = _base_prices().iloc[:65].copy()  # only 65 rows to start
    for i, col in enumerate(prices.columns[:6]):
        prices.iloc[i, prices.columns.get_loc(col)] = np.nan       # rows 0-5, one NaN each
    for i in range(6, 12):
        prices.iloc[i, 0] = np.nan                                  # rows 6-11, column 0
    # 12 distinct rows affected -> 65-12=53 surviving rows < 60 minimum
    try:
        load_universe_from_csv(_csv_bytes(prices), K=5)
        check("2b. raises ValueError once row-dropping goes below the minimum", False, "did not raise")
    except ValueError as e:
        msg = str(e)
        check("2b. raises ValueError once row-dropping goes below the minimum", True)
        check("2b-note. error message is judge-readable (mentions row count)", "row" in msg.lower(), msg)
        print(f"    -> message: {msg}")
    except Exception as e:
        check("2b. raises ValueError (not some other exception type)", False,
              f"raised {type(e).__name__} instead: {e}")


def test_constant_column_warns_and_drops():
    print("\n=== 3. A CSV with one constant-price column: should WARN + drop it, NOT error ===")
    prices = _base_prices()
    const_col = prices.columns[3]
    prices[const_col] = 100.0  # zero variance
    try:
        u = load_universe_from_csv(_csv_bytes(prices), K=5)
        check("3a. loader succeeds (does not raise) for one constant column", True)
        check("3b. n_assets reduced by exactly 1 (the constant column dropped)",
              u["n_assets"] == 7, f"got {u['n_assets']}")
        check("3c. dropped ticker no longer in tickers list", const_col not in u["tickers"])
        check("3d. a clear note names the dropped column",
              any(const_col in n for n in u["load_notes"]), f"load_notes={u['load_notes']}")
    except Exception as e:
        check("3a. loader succeeds (does not raise) for one constant column", False,
              f"raised {type(e).__name__}: {e}")


def test_too_few_rows():
    print("\n=== 4. A CSV with too few rows (30 < 60 minimum): should raise ValueError ===")
    prices = _base_prices().iloc[:30].copy()
    try:
        load_universe_from_csv(_csv_bytes(prices), K=5)
        check("4a. raises ValueError for too few rows", False, "did not raise")
    except ValueError as e:
        check("4a. raises ValueError for too few rows", True)
        check("4b. message mentions the minimum row requirement", "60" in str(e), str(e))
        print(f"    -> message: {e}")
    except Exception as e:
        check("4a. raises ValueError (not some other exception type)", False,
              f"raised {type(e).__name__} instead: {e}")


def test_non_numeric_cell():
    print("\n=== 5. A CSV with a non-numeric cell: should raise ValueError naming the column ===")
    prices = _base_prices().astype(object)
    bad_col = prices.columns[5]
    prices.iloc[20, prices.columns.get_loc(bad_col)] = "not_a_number"
    try:
        load_universe_from_csv(_csv_bytes(prices), K=5)
        check("5a. raises ValueError for a non-numeric cell", False, "did not raise")
    except ValueError as e:
        msg = str(e)
        check("5a. raises ValueError for a non-numeric cell", True)
        check("5b. message names the offending column", bad_col in msg, msg)
        print(f"    -> message: {e}")
    except Exception as e:
        check("5a. raises ValueError (not some other exception type)", False,
              f"raised {type(e).__name__} instead: {e}")


def test_non_positive_price():
    print("\n=== 6. A CSV with a non-positive price: should raise ValueError naming the column ===")
    prices = _base_prices()
    bad_col = prices.columns[1]
    prices.iloc[15, prices.columns.get_loc(bad_col)] = -5.0
    try:
        load_universe_from_csv(_csv_bytes(prices), K=5)
        check("6a. raises ValueError for a non-positive price", False, "did not raise")
    except ValueError as e:
        msg = str(e)
        check("6a. raises ValueError for a non-positive price", True)
        check("6b. message names the offending column", bad_col in msg, msg)
        print(f"    -> message: {e}")
    except Exception as e:
        check("6a. raises ValueError (not some other exception type)", False,
              f"raised {type(e).__name__} instead: {e}")


def test_too_few_asset_columns():
    print("\n=== 7. A CSV with only 1 asset column: should raise ValueError ===")
    prices = _base_prices().iloc[:, :1].copy()
    try:
        load_universe_from_csv(_csv_bytes(prices), K=None)
        check("7a. raises ValueError for <2 asset columns", False, "did not raise")
    except ValueError as e:
        check("7a. raises ValueError for <2 asset columns", True)
        print(f"    -> message: {e}")
    except Exception as e:
        check("7a. raises ValueError (not some other exception type)", False,
              f"raised {type(e).__name__} instead: {e}")


def main():
    test_happy_path()
    test_missing_value_warns_not_errors()
    test_missing_values_collapse_below_minimum()
    test_constant_column_warns_and_drops()
    test_too_few_rows()
    test_non_numeric_cell()
    test_non_positive_price()
    test_too_few_asset_columns()

    print(f"\n{len(FAILURES)} failing checks.")
    if FAILURES:
        print("FAILED:", FAILURES)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
