"""
ETF Metadata: Sector Tags, Asset Classes, and Guardrails
==========================================================
Professor's note:
  This file cannot be auto-generated from price data.
  It requires domain knowledge about what each ETF actually holds.
  Every number here is a deliberate investment policy decision.

Our 8 ETFs span 5 distinct asset classes, which is exactly what
a balanced portfolio needs:

  GROWTH ENGINE:   VOO  (US stocks)
  INTL DIVERSIFY:  VEA  (Developed markets), IEMG (Emerging markets)
  STABILITY:       BND  (US bonds), BNDX (Intl bonds), SCHP (TIPS)
  ALTERNATIVES:    GLD  (Gold — crisis hedge)
  REAL ASSETS:     VNQ  (Real estate — income + inflation hedge)

This combination gives exposure to:
  ✓ Multiple geographies (US, Developed, Emerging)
  ✓ Multiple asset classes (Equity, Fixed Income, Real Assets, Alternatives)
  ✓ Multiple risk factors (market, rates, inflation, real estate)
  ✓ Crisis resilience (GLD + BND tend to rise when equities fall)
"""

# ─────────────────────────────────────────────────────────────
#  PER-ETF METADATA
# ─────────────────────────────────────────────────────────────
#
# Guardrail design philosophy for a BALANCED portfolio:
#   - No single ETF dominates (max 35% for any equity ETF)
#   - Bonds collectively can be up to 40% (stability anchor)
#   - Gold capped at 15% (hedge, not a core holding)
#   - Real estate capped at 15% (illiquidity premium, but risky)
#   - Emerging markets capped at 20% (higher risk/return)
#   - Minimum 5% if selected (positions too small add complexity, not value)

ETF_METADATA = {
    "VOO": {
        "name":           "Vanguard S&P 500 ETF",
        "description":    "Tracks 500 largest US companies. Core equity holding.",
        "sector":         "US Equity",
        "asset_class":    "Equity",
        "geography":      "United States",
        "style":          "Blend",
        "benchmark":      "S&P 500",
        # Guardrails
        "min_weight":     0.05,   # at least 5% — meaningful allocation
        "max_weight":     0.35,   # cap at 35% — balanced means diversified
        "min_liquidity":  0.70,   # must be liquid (VOO scores 0.97 — no issue)
        "crisis_behavior":"correlated",  # falls with market in crises
    },
    "BND": {
        "name":           "Vanguard Total Bond Market ETF",
        "description":    "US investment-grade bonds: government + corporate.",
        "sector":         "US Fixed Income",
        "asset_class":    "Fixed Income",
        "geography":      "United States",
        "style":          "Core",
        "benchmark":      "Bloomberg US Aggregate Bond Index",
        "min_weight":     0.05,
        "max_weight":     0.30,   # key ballast — but not the whole portfolio
        "min_liquidity":  0.30,   # less liquid than equities, still fine
        "crisis_behavior":"defensive",   # tends to rise when equities fall
    },
    "BNDX": {
        "name":           "Vanguard Total International Bond ETF",
        "description":    "Investment-grade bonds from non-US issuers. USD-hedged.",
        "sector":         "International Fixed Income",
        "asset_class":    "Fixed Income",
        "geography":      "International",
        "style":          "Core",
        "benchmark":      "Bloomberg Global Aggregate ex-USD Float Adjusted Index",
        "min_weight":     0.05,
        "max_weight":     0.20,   # complement to BND, not a replacement
        "min_liquidity":  0.10,   # lower liquidity — BNDX scores 0.14
        "crisis_behavior":"defensive",
    },
    "GLD": {
        "name":           "SPDR Gold Shares ETF",
        "description":    "Physical gold. Crisis hedge and inflation protection.",
        "sector":         "Commodities",
        "asset_class":    "Alternative",
        "geography":      "Global",
        "style":          "Defensive",
        "benchmark":      "Gold spot price (LBMA)",
        "min_weight":     0.05,
        "max_weight":     0.15,   # hedge — never a large position
        "min_liquidity":  0.60,
        "crisis_behavior":"hedge",  # often RISES during equity crashes
    },
    "IEMG": {
        "name":           "iShares Core MSCI Emerging Markets ETF",
        "description":    "Stocks from Brazil, China, India, Taiwan, etc.",
        "sector":         "Emerging Market Equity",
        "asset_class":    "Equity",
        "geography":      "Emerging Markets",
        "style":          "Blend",
        "benchmark":      "MSCI Emerging Markets Investable Market Index",
        "min_weight":     0.05,
        "max_weight":     0.20,   # higher risk — capped tighter
        "min_liquidity":  0.40,
        "crisis_behavior":"correlated",  # amplifies equity moves
    },
    "SCHP": {
        "name":           "Schwab US TIPS ETF",
        "description":    "US Treasury Inflation-Protected Securities. Beats inflation.",
        "sector":         "US Inflation-Protected Fixed Income",
        "asset_class":    "Fixed Income",
        "geography":      "United States",
        "style":          "Inflation Protection",
        "benchmark":      "Bloomberg US Treasury Inflation-Linked Bond Index",
        "min_weight":     0.05,
        "max_weight":     0.20,   # specific role: inflation hedge in bond sleeve
        "min_liquidity":  0.00,   # lowest liquidity (scores 0.0) — still acceptable
        "crisis_behavior":"defensive",
    },
    "VEA": {
        "name":           "Vanguard FTSE Developed Markets ETF",
        "description":    "Stocks from Europe, Japan, Australia, Canada.",
        "sector":         "Developed Market Equity",
        "asset_class":    "Equity",
        "geography":      "Developed International",
        "style":          "Blend",
        "benchmark":      "FTSE Developed All Cap ex US Index",
        "min_weight":     0.05,
        "max_weight":     0.25,   # diversifies US equity concentration
        "min_liquidity":  0.40,
        "crisis_behavior":"correlated",  # moves with global equities
    },
    "VNQ": {
        "name":           "Vanguard Real Estate ETF",
        "description":    "US REITs: offices, apartments, data centers, malls.",
        "sector":         "Real Estate",
        "asset_class":    "Real Assets",
        "geography":      "United States",
        "style":          "Income",
        "benchmark":      "MSCI US Investable Market Real Estate 25/50 Index",
        "min_weight":     0.05,
        "max_weight":     0.15,   # real estate is rate-sensitive — keep moderate
        "min_liquidity":  0.30,
        "crisis_behavior":"correlated",  # fell hard in 2008 and 2020
    },
}


# ─────────────────────────────────────────────────────────────
#  SECTOR-LEVEL GUARDRAILS
# ─────────────────────────────────────────────────────────────
#
# For a balanced portfolio, no single asset class should
# dominate. These caps are enforced in the QUBO sector penalty.
#
# Design rationale:
#   Equity total (VOO + VEA + IEMG) capped at 60%
#     → balanced means you're not an equity-only fund
#   Fixed Income total (BND + BNDX + SCHP) capped at 50%
#     → you need some growth, not just capital preservation
#   Alternatives (GLD) capped at 15%
#   Real Assets (VNQ) capped at 15%

SECTOR_GUARDRAILS = {
    "US Equity": {
        "max_sector_weight": 0.35,
        "description": "Single largest equity ETF (VOO) cap"
    },
    "Developed Market Equity": {
        "max_sector_weight": 0.25,
        "description": "International developed (VEA) cap"
    },
    "Emerging Market Equity": {
        "max_sector_weight": 0.20,
        "description": "Emerging markets (IEMG) cap — higher risk"
    },
    "US Fixed Income": {
        "max_sector_weight": 0.30,
        "description": "US bonds (BND) cap"
    },
    "International Fixed Income": {
        "max_sector_weight": 0.20,
        "description": "International bonds (BNDX) cap"
    },
    "US Inflation-Protected Fixed Income": {
        "max_sector_weight": 0.20,
        "description": "TIPS (SCHP) cap"
    },
    "Commodities": {
        "max_sector_weight": 0.15,
        "description": "Gold (GLD) cap — hedge, not core"
    },
    "Real Estate": {
        "max_sector_weight": 0.15,
        "description": "REITs (VNQ) cap — rate sensitive"
    },
}

# ─────────────────────────────────────────────────────────────
#  ASSET CLASS GUARDRAILS (portfolio-level)
# ─────────────────────────────────────────────────────────────
#
# These are the big-picture guardrails for a balanced fund.
# Total equity (all equity ETFs combined) should be 40-65%.
# Total fixed income should be 25-50%.

ASSET_CLASS_GUARDRAILS = {
    "Equity":        {"min": 0.35, "max": 0.65},
    "Fixed Income":  {"min": 0.20, "max": 0.50},
    "Alternative":   {"min": 0.00, "max": 0.15},
    "Real Assets":   {"min": 0.00, "max": 0.15},
}

# ─────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def get_sector_map(tickers: list) -> dict:
    """Return {index: sector} dict for use in PortfolioQUBO."""
    return {i: ETF_METADATA[t]["sector"] for i, t in enumerate(tickers) if t in ETF_METADATA}

def get_sector_limits(tickers: list) -> dict:
    """Return {sector: max_weight} for the given ticker list."""
    limits = {}
    for t in tickers:
        if t in ETF_METADATA:
            sector = ETF_METADATA[t]["sector"]
            if sector in SECTOR_GUARDRAILS:
                limits[sector] = SECTOR_GUARDRAILS[sector]["max_sector_weight"]
    return limits

def get_weight_bounds(tickers: list) -> tuple:
    """Return (min_weights_array, max_weights_array) for QP solver."""
    import numpy as np
    mins = np.array([ETF_METADATA[t]["min_weight"] for t in tickers if t in ETF_METADATA])
    maxs = np.array([ETF_METADATA[t]["max_weight"] for t in tickers if t in ETF_METADATA])
    return mins, maxs


if __name__ == "__main__":
    print("=== ETF METADATA SUMMARY ===\n")
    for ticker, meta in ETF_METADATA.items():
        print(f"{ticker}: {meta['name']}")
        print(f"  Sector: {meta['sector']} | Asset Class: {meta['asset_class']}")
        print(f"  Weight bounds: [{meta['min_weight']:.0%} - {meta['max_weight']:.0%}]")
        print(f"  Crisis behavior: {meta['crisis_behavior']}")
        print()
