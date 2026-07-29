"""
data/universe_loader.py
=======================
Single entry point for loading any supported asset universe.

Usage:
    from data.universe_loader import load_universe
    u = load_universe(n_assets=16)          # K comes from the registry
    u = load_universe(n_assets=16, K=6)     # or override it

What changed from the original version, and why
-----------------------------------------------
1. KEY NORMALISATION. synthetic_data_16 returned `sector_map`, `sector_limits`
   and `asset_class_map`; synthetic_data_25 and _31 did not. Anything written
   against the 16-asset universe crashed on 25 and 31. Every universe now
   returns the same keys.

2. ASSET CLASSES FOR 25 AND 31. Those modules define EQUITY_INDICES,
   FIXED_INC_INDICES, ALT_INDICES and REAL_ASSET_INDICES at module level but
   never exported them. They are now read directly and turned into
   `asset_class_map` and `class_groups`.

3. AN 8-ASSET UNIVERSE. The first 8 tickers of the 16-asset universe are
   exactly the 8 ETFs in etf_metadata.py, in the same order, so the 8-asset
   instance is an exact sub-block: mu[:8], Sigma[:8,:8]. n=8 gives 2^8 = 256
   states and C(8,4) = 70 feasible ones — small enough to reproduce every
   diagnostic in the model spec (the broken rows, gradient-descent vs
   Nelder-Mead) in seconds, on real-calibrated statistics.

4. `K` IS TOP LEVEL and overridable. It used to be buried in config["n_select"].

5. SIMULATION COST REPORTING. `simulation_cost()` returns the dense (2^n) and
   K-sector (C(n,K)) state-space sizes so callers can fail loudly instead of
   trying to allocate 34 GB for n=31.

6. CLASS GUARDRAILS attached from data.guardrails, replacing the per-asset
   caps, which are meaningless under equal weighting. See that module.

Note on the data itself: mu, sigma and the correlation matrix in these modules
were calibrated from 3,293 days of real ETF history. Only the price paths are
simulated, and the quantum pipeline never reads the price paths — it consumes
`mu` and `cov_matrix` directly. Do not describe this data as "invented".
"""

from __future__ import annotations

import warnings
from math import comb
from typing import Dict, List, Optional

import numpy as np

from data.synthetic_data_16 import generate_asset_universe as _gen16
from data.synthetic_data_25 import generate_asset_universe as _gen25

import data.synthetic_data_16 as _m16
import data.synthetic_data_25 as _m25

# data/synthetic_data_31.py does not exist in this checkout (verified missing
# during validation, not just unimportable). n=31 is out of scope for the
# current validation task (16-asset head-to-head; 25-asset is arithmetic-only,
# no run). Import it lazily so a missing optional universe doesn't break
# n=8/16/25 for everyone -- n=31 itself still fails, loudly, if requested.
try:
    from data.synthetic_data_31 import generate_asset_universe as _gen31
    import data.synthetic_data_31 as _m31
except ModuleNotFoundError:
    _gen31 = None
    _m31 = None

from data.guardrails import (
    CLASS_GUARDRAILS,
    build_class_groups,
    make_feasible_fn,
    min_feasible_K,
    to_count_bounds,
)


# ─────────────────────────────────────────────────────────────
#  ASSET-CLASS RECONSTRUCTION
# ─────────────────────────────────────────────────────────────

def _asset_class_map_from_module(mod, n: int) -> Dict[int, str]:
    """Build {index: class} for any of the three synthetic modules."""
    if hasattr(mod, "ASSET_CLASS"):                      # the 16-asset module
        return {i: mod.ASSET_CLASS[t] for i, t in enumerate(mod.TICKERS[:n])}

    out: Dict[int, str] = {}
    for name, attr in (("Equity", "EQUITY_INDICES"),
                       ("Fixed Income", "FIXED_INC_INDICES"),
                       ("Alternative", "ALT_INDICES"),
                       ("Real Assets", "REAL_ASSET_INDICES")):
        for i in getattr(mod, attr, []):
            if i < n:
                out[i] = name
    missing = [i for i in range(n) if i not in out]
    if missing:
        raise ValueError(f"{mod.__name__}: assets {missing} have no asset class")
    return out


# ─────────────────────────────────────────────────────────────
#  REGISTRY
# ─────────────────────────────────────────────────────────────

UNIVERSE_REGISTRY = {
    8: {
        "generator":   _gen16,          # sliced down to the first 8 tickers
        "module":      _m16,
        "slice":       8,
        "n_select":    6,
        "description": "8-ETF core universe (VOO BND BNDX GLD IEMG SCHP VEA VNQ)",
    },
    16: {
        "generator":   _gen16,
        "module":      _m16,
        "slice":       None,
        "n_select":    8,
        "description": "16-ETF balanced universe",
    },
    25: {
        "generator":   _gen25,
        "module":      _m25,
        "slice":       None,
        "n_select":    10,
        "description": "25-ETF universe (adds sectors, intl, commodities)",
    },
    31: {
        "generator":   _gen31,
        "module":      _m31,
        "slice":       None,
        "n_select":    12,
        "description": "31-ETF universe (adds credit curve, growth, TIPS)",
    },
}


# ─────────────────────────────────────────────────────────────
#  SIMULATION COST
# ─────────────────────────────────────────────────────────────

def simulation_cost(n: int, K: int) -> dict:
    """
    State-space sizes and memory for the two simulator backends.

    dense    : all 2^n amplitudes. Needed for the diagnostic experiments where
               probability is allowed to leak out of the K-sector (uniform and
               warm-product starts, the X mixer, the "broken" rows).
    k_sector : only the C(n,K) weight-K amplitudes. Exact, not an approximation,
               because the XY mixer conserves Hamming weight. This is the
               production backend.
    """
    dense = 2 ** n
    ksec = comb(n, K)
    return {
        "dense_states": dense,
        "dense_bytes": dense * 16,
        "k_sector_states": ksec,
        "k_sector_bytes": ksec * 16,
        "pairs_per_edge": comb(n - 2, K - 1) if n >= 2 and K >= 1 else 0,
        "dense_feasible": dense <= 2 ** 22,
        "k_sector_feasible": ksec <= 5_000_000,
    }


# ─────────────────────────────────────────────────────────────
#  LOADER
# ─────────────────────────────────────────────────────────────

def load_universe(n_assets: int = 16,
                  n_days: int = 756,
                  seed: int = 42,
                  K: Optional[int] = None,
                  guardrails: Optional[dict] = None) -> dict:
    """
    Load an asset universe with a normalised schema.

    Parameters
    ----------
    n_assets : one of 8, 16, 25, 31
    n_days   : simulated trading days (price paths only; unused by the optimizer)
    seed     : RNG seed for the price simulation
    K        : cardinality. Defaults to the registry recommendation.
    guardrails : {class: (min_w, max_w)} override; defaults to CLASS_GUARDRAILS.

    Returns
    -------
    dict with, at minimum:
        n_assets, K, tickers, mu, sigma, cov_matrix, corr_matrix, liquidity,
        metadata, asset_class_map, class_groups, class_guardrails,
        class_count_bounds, equity_indices, fixed_indices, weight_bounds,
        sector_map, sector_limits, feasible, sim_cost, config,
        price_history, volumes
    """
    if n_assets not in UNIVERSE_REGISTRY:
        raise ValueError(f"Universe size {n_assets} not supported. "
                         f"Choose from: {sorted(UNIVERSE_REGISTRY)}")
    if n_assets == 31 and _gen31 is None:
        raise ModuleNotFoundError(
            "data/synthetic_data_31.py is missing from this checkout, so the "
            "31-asset universe cannot be loaded. n=8/16/25 are unaffected.")

    entry = UNIVERSE_REGISTRY[n_assets]
    mod = entry["module"]
    u = entry["generator"](n_days=n_days, seed=seed)
    cut = entry["slice"]

    n = n_assets
    K = int(K if K is not None else entry["n_select"])
    if not (1 <= K <= n):
        raise ValueError(f"K={K} out of range for n={n}")

    tickers = list(u["tickers"])[:n] if cut else list(u["tickers"])
    mu = np.asarray(u["mu"], dtype=float)[:n]
    sigma = np.asarray(u["sigma"], dtype=float)[:n]
    cov = np.asarray(u["cov_matrix"], dtype=float)[:n, :n]
    corr = np.asarray(u["corr_matrix"], dtype=float)[:n, :n]
    liq = np.asarray(u["liquidity"], dtype=float)[:n]

    # Symmetrise against accumulated float error, then verify PSD.
    cov = 0.5 * (cov + cov.T)
    min_eig = float(np.linalg.eigvalsh(cov).min())
    if min_eig < -1e-10:
        raise ValueError(f"covariance is not PSD (min eigenvalue {min_eig:.3e})")

    acm = _asset_class_map_from_module(mod, n)
    groups = build_class_groups(acm)
    gr = guardrails or CLASS_GUARDRAILS
    count_bounds = to_count_bounds(K, gr)

    sector_map = {i: mod.SECTORS[t] for i, t in enumerate(tickers)}
    sector_limits = dict(getattr(mod, "SECTOR_MAX_WEIGHTS", {}))
    weight_bounds = {i: dict(mod.WEIGHT_BOUNDS[t]) for i, t in enumerate(tickers)}

    metadata = []
    for i, t in enumerate(tickers):
        m = dict(u["metadata"][i])
        m["asset_class"] = acm[i]
        m["index"] = i
        metadata.append(m)

    prices = u["price_history"]
    volumes = u["volumes"]
    if cut:
        prices = prices.iloc[:, :n]
        volumes = volumes.iloc[:, :n]

    out = {
        "n_assets":           n,
        "K":                  K,
        "tickers":            tickers,
        "mu":                 mu,
        "sigma":              sigma,
        "cov_matrix":         cov,
        "corr_matrix":        corr,
        "liquidity":          liq,
        "metadata":           metadata,
        "asset_class_map":    acm,
        "class_groups":       groups,
        "class_guardrails":   dict(gr),
        "class_count_bounds": count_bounds,
        "equity_indices":     sorted(groups.get("Equity", [])),
        "fixed_indices":      sorted(groups.get("Fixed Income", [])),
        "weight_bounds":      weight_bounds,
        "sector_map":         sector_map,
        "sector_limits":      sector_limits,
        "price_history":      prices,
        "volumes":            volumes,
        "min_eigenvalue":     min_eig,
        "sim_cost":           simulation_cost(n, K),
    }
    kmin = min_feasible_K(weight_bounds)
    out["min_feasible_K"] = kmin
    if K < kmin:
        warnings.warn(
            f"n={n}, K={K}: the {K} largest per-asset caps sum to less than 1, so "
            f"NO fully-invested long-only portfolio exists. Every allocation will "
            f"return 'infeasible'. Smallest workable K is {kmin}.",
            RuntimeWarning, stacklevel=2)
    out["feasible"] = make_feasible_fn(n, K, groups, gr)
    out["config"] = {
        "n_assets":    n,
        "n_select":    K,
        "description": entry["description"],
        "seed":        seed,
        "n_days":      n_days,
    }
    return out


def list_universes() -> None:
    print("Supported asset universes:")
    for n, e in sorted(UNIVERSE_REGISTRY.items()):
        sc = simulation_cost(n, e["n_select"])
        print(f"  n={n:2d}  K={e['n_select']:2d}  "
              f"dense 2^n={sc['dense_states']:>13,}  "
              f"C(n,K)={sc['k_sector_states']:>12,}  "
              f"{e['description']}")


if __name__ == "__main__":
    list_universes()
