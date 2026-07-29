"""
data/guardrails.py
==================
Single source of truth for the constraints the quantum model has to respect.

Why this file exists
--------------------
The three synthetic universes (16 / 25 / 31) each carry their own per-ETF
WEIGHT_BOUNDS and (only the 16 one) SECTOR_MAX_WEIGHTS. Those bounds were
written for a *continuous-weight* optimizer, where a solver can give GLD 8%.

The quantum model does not have continuous weights. It picks exactly K assets
and gives each one w = 1/K. That single fact changes what a "cap" means:

    A per-asset cap only ever compares  1/K  against  cap_i.
    It is therefore not a portfolio constraint at all — it is an
    ELIGIBILITY TEST that either passes or fails identically for every
    portfolio containing asset i.

At K = 8 on the 16-asset universe, 1/K = 12.5%, and four assets have caps
below that (GLD 10%, VNQ 10%, XLE 10%, XLP 12%). Applied naively, those four
assets acquire a constant penalty in every portfolio that holds them, which
silently deletes them from the universe — including GLD, which is in the true
optimum. `audit()` below detects exactly this and refuses to stay quiet.

What we use instead
-------------------
Class-level guardrails on the four broad asset classes. These are genuine
portfolio constraints (they depend on how many of each class you hold), they
match ASSET_CLASS_GUARDRAILS in etf_metadata.py, and they are the direct
analogue of the "equity <= 70%, bonds >= 20%" guardrails in the model spec.

Because weights are equal, every class bound converts exactly to a count bound:

    w_class = k_class / K   in [min_w, max_w]
    <=>     k_class in [ceil(min_w * K), floor(max_w * K)]
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────
#  CLASS GUARDRAILS  (weight fractions of the whole portfolio)
# ─────────────────────────────────────────────────────────────
#  Mirrors ASSET_CLASS_GUARDRAILS in etf_metadata.py.
#  These are the ONLY guardrails the quantum cost function penalises.

CLASS_GUARDRAILS: Dict[str, Tuple[float, float]] = {
    "Equity":       (0.35, 0.65),
    "Fixed Income": (0.20, 0.50),
    "Alternative":  (0.00, 0.15),
    "Real Assets":  (0.00, 0.15),
}

CLASS_ORDER = ["Equity", "Fixed Income", "Alternative", "Real Assets"]


# ─────────────────────────────────────────────────────────────
#  CONVERSION TO COUNT FORM
# ─────────────────────────────────────────────────────────────

def to_count_bounds(K: int,
                    guardrails: Dict[str, Tuple[float, float]] = None,
                    granular_min_one: bool = True
                    ) -> Dict[str, Tuple[int, int]]:
    """
    Convert weight-fraction class bounds to integer asset-count bounds.

    Exact under equal weighting: w_class = k_class / K.
    Returned bounds are inclusive.

    granular_min_one
        Equal weighting has a granularity of 1/K, so a class cap below 1/K
        rounds down to zero and bans the class outright. At K = 4 the 15%
        Alternative cap becomes floor(0.6) = 0, which deletes GLD from the
        universe even though gold is a deliberate part of the policy — and at
        n = 16 the same cap rounds to 1 and GLD is in the true optimum. That
        is rounding deciding investment policy, which is not acceptable.

        With this flag on, any class whose cap is strictly positive is allowed
        at least one asset. Turn it off to get literal floor() semantics, but
        then check `empty_class_windows` in audit() before trusting results.
    """
    guardrails = guardrails or CLASS_GUARDRAILS
    out = {}
    for cls, (lo_w, hi_w) in guardrails.items():
        lo = int(math.ceil(lo_w * K - 1e-9))
        hi = int(math.floor(hi_w * K + 1e-9))
        if granular_min_one and hi_w > 0.0 and hi == 0:
            hi = 1
        out[cls] = (max(0, lo), min(K, hi))
    return out


def build_class_groups(asset_class_map: Dict[int, str]) -> Dict[str, List[int]]:
    """{class_name: [asset indices]} — the groups `g` in Algorithm 1."""
    groups: Dict[str, List[int]] = {c: [] for c in CLASS_ORDER}
    for i, cls in sorted(asset_class_map.items()):
        groups.setdefault(cls, []).append(i)
    return {c: v for c, v in groups.items() if v}


# ─────────────────────────────────────────────────────────────
#  FEASIBILITY PREDICATE
# ─────────────────────────────────────────────────────────────

def make_feasible_fn(n: int, K: int,
                     class_groups: Dict[str, List[int]],
                     guardrails: Dict[str, Tuple[float, float]] = None):
    """
    Return feasible(s) -> bool for an integer bitstring s.

    Checks class guardrails only. Cardinality is NOT checked here: under the
    XY mixer it is structurally guaranteed, and Algorithm 11 explicitly says
    this filter is for guardrails. Assert cardinality separately.
    """
    guardrails = guardrails or CLASS_GUARDRAILS
    masks = {}
    for cls, idxs in class_groups.items():
        m = 0
        for i in idxs:
            m |= (1 << i)
        masks[cls] = m
    bounds = to_count_bounds(K, guardrails)

    def feasible(s: int) -> bool:
        for cls, m in masks.items():
            lo, hi = bounds.get(cls, (0, K))
            k = bin(s & m).count("1")
            if k < lo or k > hi:
                return False
        return True

    return feasible


def class_weight_matrix(n: int, class_groups: Dict[str, List[int]]) -> Tuple[np.ndarray, List[str]]:
    """
    (C, names) where C[c, i] = 1 if asset i is in class c.
    Lets you compute all class weights for a batch of portfolios as B @ C.T.
    """
    names = [c for c in CLASS_ORDER if c in class_groups]
    names += [c for c in class_groups if c not in names]
    C = np.zeros((len(names), n))
    for r, c in enumerate(names):
        for i in class_groups[c]:
            C[r, i] = 1.0
    return C, names


# ─────────────────────────────────────────────────────────────
#  AUDIT — run this before trusting any guardrail configuration
# ─────────────────────────────────────────────────────────────

def min_feasible_K(weight_bounds: Dict[int, dict]) -> int:
    """
    Smallest K for which a fully-invested long-only portfolio can exist at all.

    Under continuous weights the binding condition is sum of the K largest caps
    >= 1. With these ETF caps (max 0.25, several at 0.10) that means K >= 6 on
    the 8- and 16-asset universes and K >= 5 on the larger ones. Below that,
    EVERY subset is infeasible and the allocator returns `infeasible` for all of
    them — which looks like a solver problem and is actually a policy problem.
    """
    caps = sorted((b["max"] for b in weight_bounds.values()), reverse=True)
    total = 0.0
    for k, c in enumerate(caps, start=1):
        total += c
        if total >= 1.0 - 1e-12:
            return k
    return len(caps) + 1


def audit(universe: dict, verbose: bool = True) -> dict:
    """
    Check that the guardrail configuration is coherent with equal weighting.

    Reports, and flags as problems:
      1. per-asset caps below 1/K  (asset silently deleted from the universe)
      2. per-asset floors above 1/K (asset can never be held)
      3. class bounds that no K-subset can satisfy (count window empty)
      4. class bounds whose count window is a single value (constraint is rigid)
    """
    n = universe["n_assets"]
    K = universe["K"]
    w = 1.0 / K
    tickers = universe["tickers"]
    wb = universe.get("weight_bounds", {})
    groups = universe["class_groups"]
    bounds = to_count_bounds(K, universe.get("class_guardrails", CLASS_GUARDRAILS))

    caps_below = [(tickers[i], b["max"]) for i, b in wb.items() if b["max"] < w - 1e-12]
    floors_above = [(tickers[i], b["min"]) for i, b in wb.items() if b["min"] > w + 1e-12]

    empty, rigid = [], []
    for cls, (lo, hi) in bounds.items():
        size = len(groups.get(cls, []))
        hi_eff = min(hi, size)
        if lo > hi_eff:
            empty.append((cls, lo, hi, size))
        elif lo == hi_eff:
            rigid.append((cls, lo, size))

    kmin = min_feasible_K(wb) if wb else 1
    box_ok = K >= kmin

    total_lo = sum(lo for lo, _ in bounds.values())
    total_hi = sum(min(hi, len(groups.get(c, []))) for c, (lo, hi) in bounds.items())
    budget_ok = total_lo <= K <= total_hi

    report = {
        "n": n, "K": K, "equal_weight": w,
        "min_feasible_K": kmin,
        "box_feasible": box_ok,
        "count_bounds": bounds,
        "caps_below_equal_weight": caps_below,
        "floors_above_equal_weight": floors_above,
        "empty_class_windows": empty,
        "rigid_class_windows": rigid,
        "class_count_budget_ok": budget_ok,
        "class_count_budget": (total_lo, K, total_hi),
    }

    if verbose:
        print(f"\n=== GUARDRAIL AUDIT  n={n} K={K}  (each held asset = {w:.4%}) ===")
        print("Class count windows (inclusive):")
        for cls, (lo, hi) in bounds.items():
            size = len(groups.get(cls, []))
            print(f"  {cls:<14} {lo} .. {min(hi, size)}   (universe has {size})")
        print(f"Count budget: sum(min)={total_lo} <= K={K} <= sum(max)={total_hi}"
              f"  {'OK' if budget_ok else 'INFEASIBLE'}")
        if not box_ok:
            print(f"\n  !! NO PORTFOLIO IS FEASIBLE AT K={K}. The {K} largest per-asset")
            print(f"     caps sum to less than 1, so a fully-invested long-only")
            print(f"     portfolio cannot exist. Smallest workable K is {kmin}.")
        if caps_below:
            print("\n  !! per-asset max_weight below 1/K — these assets would carry a")
            print("     constant penalty in every portfolio holding them, i.e. be deleted:")
            for t, c in caps_below:
                print(f"       {t}: cap {c:.0%} < {w:.2%}")
            print("     -> per-asset caps are NOT applied by the quantum cost. Class")
            print("        guardrails are used instead. This is deliberate; see module docstring.")
        if floors_above:
            print(f"\n  !! per-asset min_weight above 1/K: {floors_above}")
        if empty:
            print(f"\n  !! EMPTY class windows (no portfolio can satisfy these): {empty}")
        if rigid:
            print(f"\n  note: rigid class windows (exactly one legal count): {rigid}")

    return report


__all__ = [
    "CLASS_GUARDRAILS", "CLASS_ORDER", "to_count_bounds", "build_class_groups",
    "make_feasible_fn", "class_weight_matrix", "audit", "min_feasible_K",
]
