"""
portfolio_qaoa/sweep_config.py
==============================
Configuration for the n-scaling experiment at K=4.

The question
------------
Does the quantum step (XY + warm Dicke QAOA) beat its own warm-start prior, and
does that advantage GROW with n? The warm prior already solves small instances
well; the hope is that as the combinatorial landscape gets harder with n, the
quantum step pulls ahead.

Two hard facts shape the experiment:

1. The dense statevector is 2^n, so the QUANTUM step is only simulable to about
   n=20 (n=24 is ~1 day per row, n=31 needs 34 GB). The CLASSICAL benchmark and
   the warm-prior baseline scale with C(n,4), which is tiny, and run to n=31 in
   seconds. So the trend has three curves, and only the quantum one is capped.

2. K=4 breaks the default guardrails two ways, both fixed here:
   - Equal weight is 1/4 = 25% per asset, but the default Alternative and Real
     Assets CLASS caps are 15%. A single alt/REIT position (25%) then breaks its
     class cap. -> widen those class caps to 30%.
   - 30 of 31 assets have PER-ASSET caps below 25% (GLD 10%, most bonds 15-20%),
     so no fully-invested 4-asset portfolio can satisfy them: min_feasible_K is
     5-6 under the default caps. -> raise every per-asset cap to at least 30%.
   Both changes are investment-policy relaxations made to keep K=4 a well-posed
   MECHANISM experiment. Say so in the writeup; do not present K=4 with these
   caps as a policy recommendation.

   These same relaxed bounds (K4_CLASS_GUARDRAILS, PER_ASSET_CAP_FLOOR,
   PER_ASSET_MIN) are reused as-is for K=6 and K=8 sweeps (build_ladder_universe
   takes K as a real parameter, not a hardcoded 4 -- to_count_bounds(K, ...)
   recomputes the count window for whatever K is passed). They are, if
   anything, MORE generous relative to equal weight at higher K (1/6=16.7%,
   1/8=12.5%, both well under the 30% floor), so feasibility only gets easier,
   not harder, as K grows. The "K4_" prefix is a historical name from when this
   was written for K=4 specifically -- not a constraint that the code only
   supports K=4. Run audit_ladder_feasibility(K) below before a full sweep at a
   new K to catch any empty class-count window early rather than mid-run.

Nested ladder
-------------
Every universe size slices the FIRST n tickers from the 31-asset universe, so
each is a strict sub-block of the same mu, Sigma, and asset-class map. n is the
only thing that varies across the ladder, which is what a scaling study needs.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from data.universe_loader import load_universe
from data.guardrails import min_feasible_K
from portfolio.objective import ObjectiveSpec, RiskMode

# ── K=4 guardrail relaxations ───────────────────────────────────────────────

K4_CLASS_GUARDRAILS: Dict[str, Tuple[float, float]] = {
    "Equity":       (0.25, 0.75),   # was (0.35, 0.65); 1 of 4 = 25% must be allowed
    "Fixed Income": (0.00, 0.75),   # was (0.20, 0.50)
    "Alternative":  (0.00, 0.30),   # was (0.00, 0.15); a single 25% alt must fit
    "Real Assets":  (0.00, 0.30),   # was (0.00, 0.15)
}

PER_ASSET_CAP_FLOOR = 0.30          # every asset may hold up to 30% at K=4
PER_ASSET_MIN = 0.05                # 4 x 5% = 20% <= 100%, fine

# The n-ladder. With the K-sector backend the quantum step is simulable to the
# ladder ceiling (31 = largest synthetic universe), not the old dense n=20.
LADDER = [10, 12, 14, 16, 18, 20, 24, 28, 31]
N_QUANTUM_MAX = 31                  # K-sector ceiling for this ladder (was 20, dense)
LADDER_MAX = 31                     # largest universe available (synthetic_data_31)


def build_ladder_universe(n: int, K: int = 4, n_days: int = 756,
                          seed: int = 42) -> dict:
    """
    Load the n-asset nested-ladder universe (first n tickers of the 31-asset
    set) with K=4 guardrails and widened per-asset caps.

    Returns the same dict schema as load_universe, with class_guardrails and
    weight_bounds overridden for K=4 feasibility.
    """
    if n < K:
        raise ValueError(f"n={n} < K={K}: cannot choose K assets from fewer than K")
    if n > LADDER_MAX:
        raise ValueError(
            f"n={n} exceeds the ladder ceiling of {LADDER_MAX}. The nested ladder "
            f"slices the first n tickers from the {LADDER_MAX}-asset synthetic "
            f"universe, so n>{LADDER_MAX} is not available. To go higher you would "
            f"need a larger source universe (e.g. a synthetic_data_{n}.py); do not "
            f"fabricate assets to extend it.")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u = load_universe(31, n_days=n_days, seed=seed, K=K,
                          guardrails=K4_CLASS_GUARDRAILS)

    # slice to the first n assets
    for key in ("tickers", "mu", "sigma", "liquidity"):
        u[key] = u[key][:n] if not isinstance(u[key], list) else u[key][:n]
    u["mu"] = np.asarray(u["mu"])[:n]
    u["sigma"] = np.asarray(u["sigma"])[:n]
    u["cov_matrix"] = np.asarray(u["cov_matrix"])[:n, :n]
    u["corr_matrix"] = np.asarray(u["corr_matrix"])[:n, :n]
    u["liquidity"] = np.asarray(u["liquidity"])[:n]
    u["n_assets"] = n
    u["K"] = K

    # rebuild asset-class structures for the slice
    u["asset_class_map"] = {i: c for i, c in u["asset_class_map"].items() if i < n}
    from data.guardrails import build_class_groups, to_count_bounds, make_feasible_fn
    u["class_groups"] = build_class_groups(u["asset_class_map"])
    u["class_count_bounds"] = to_count_bounds(K, K4_CLASS_GUARDRAILS)

    # widen per-asset caps so any equal-weight K=4 portfolio is box-feasible
    wb = {}
    for i in range(n):
        b = dict(u["weight_bounds"][i])
        b["max"] = max(b["max"], PER_ASSET_CAP_FLOOR)
        b["min"] = min(b["min"], PER_ASSET_MIN)
        wb[i] = b
    u["weight_bounds"] = wb

    kmin = min_feasible_K(wb)
    if K < kmin:
        raise ValueError(
            f"n={n}, K={K}: still box-infeasible after widening (min_feasible_K={kmin}). "
            f"Raise PER_ASSET_CAP_FLOOR.")

    u["feasible"] = make_feasible_fn(n, K, u["class_groups"], K4_CLASS_GUARDRAILS)
    u["equity_indices"] = sorted(u["class_groups"].get("Equity", []))
    u["fixed_indices"] = sorted(u["class_groups"].get("Fixed Income", []))
    u["min_feasible_K"] = kmin
    u["config"] = {"n_assets": n, "n_select": K, "seed": seed, "n_days": n_days,
                   "description": f"K=4 ladder slice, first {n} of 31 ETFs"}
    return u


def build_ladder_spec(n: int, K: int = 4, lam: float = 1.2,
                      risk_mode: str = RiskMode.VOLATILITY) -> ObjectiveSpec:
    """ObjectiveSpec for the n-asset ladder slice at K=4."""
    u = build_ladder_universe(n, K=K)
    return ObjectiveSpec.from_universe(u, lam=lam, risk_mode=risk_mode)


def audit_ladder_feasibility(K: int = 4, ladder=None, verbose: bool = True) -> bool:
    """
    Cheap pre-flight check: for every n in the ladder, confirm
      (a) min_feasible_K (box feasibility from per-asset caps) <= K, and
      (b) every class-count window (lo, hi) from K4_CLASS_GUARDRAILS at this K
          is non-empty (lo <= hi) given that n's actual class sizes.

    This costs milliseconds (no enumeration, no solves) and exists so a new K
    fails loudly here rather than partway through an hours-long sweep. Returns
    True iff every n in the ladder is feasible.
    """
    from data.guardrails import to_count_bounds

    ladder = ladder or LADDER
    ok = True
    bounds = to_count_bounds(K, K4_CLASS_GUARDRAILS)
    for n in ladder:
        if n < K:
            continue
        u = build_ladder_universe(n, K=K)
        kmin = u["min_feasible_K"]
        box_ok = K >= kmin
        empty = []
        for cls, (lo, hi) in bounds.items():
            size = len(u["class_groups"].get(cls, []))
            hi_eff = min(hi, size)
            if lo > hi_eff:
                empty.append((cls, lo, hi_eff, size))
        row_ok = box_ok and not empty
        ok = ok and row_ok
        if verbose:
            status = "OK" if row_ok else "INFEASIBLE"
            print(f"  n={n:>3} K={K}: min_feasible_K={kmin}  {status}"
                  + ("" if row_ok else f"  box_ok={box_ok} empty_classes={empty}"))
    if verbose:
        print(f"audit_ladder_feasibility(K={K}): {'ALL OK' if ok else 'FAILED -- see above'}")
    return ok


__all__ = ["K4_CLASS_GUARDRAILS", "PER_ASSET_CAP_FLOOR", "LADDER",
           "N_QUANTUM_MAX", "build_ladder_universe", "build_ladder_spec",
           "audit_ladder_feasibility"]
