"""
Synthetic ETF Data Generator — 16-Asset Balanced Portfolio
============================================================
Generates synthetic price histories for 16 ETFs, statistically
calibrated to real market data (2013-06-04 to 2026-07-08) but
containing NO real prices. Fully compliant with challenge rules.

WHY THIS APPROACH:
  We extract the statistical fingerprint of 16 real ETFs — their
  expected returns, volatilities, and cross-asset correlations —
  then use Multivariate Geometric Brownian Motion (GBM) to simulate
  new price paths that are statistically identical but numerically
  synthetic. No actual market data is stored or published.

THE 16 ETFs AND THEIR ROLES:
  ── Growth Engine ──────────────────────────────────────────
  VOO   Vanguard S&P 500 ETF            (US large-cap core)
  QQQ   Invesco Nasdaq-100 ETF          (tech/growth tilt)
  IWM   iShares Russell 2000 ETF        (small-cap factor)

  ── International Diversification ──────────────────────────
  VEA   Vanguard Developed Markets ETF  (Europe, Japan, Canada)
  IEMG  iShares Emerging Markets ETF    (Brazil, China, India)

  ── Defensive Equity ───────────────────────────────────────
  XLV   Health Care Select Sector SPDR  (recession resilient)
  XLP   Consumer Staples Select SPDR    (recession proof)
  XLE   Energy Select Sector SPDR       (commodity correlation)

  ── Bond Stability ─────────────────────────────────────────
  BND   Vanguard Total Bond Market ETF  (US broad bonds)
  BNDX  Vanguard Intl Bond ETF          (international bonds)
  SCHP  Schwab US TIPS ETF              (inflation protection)
  IEF   iShares 7-10yr Treasury ETF     (medium duration)
  TLT   iShares 20+yr Treasury ETF      (long duration, crisis hedge)
  LQD   iShares Investment Grade Corp   (credit spread exposure)

  ── Alternatives ───────────────────────────────────────────
  GLD   SPDR Gold Shares ETF            (crisis hedge)

  ── Real Assets ────────────────────────────────────────────
  VNQ   Vanguard Real Estate ETF        (REITs, income)

DATA SOURCE:
  Yahoo Finance daily Adj Close prices, 2013-06-04 to 2026-07-08.
  3,293 common trading days (binding constraint: BNDX inception).
  Binding constraint: BNDX started 2013-06-04, shortest history.
  XLE -22.5% on 2020-03-09 confirmed real (COVID + Saudi oil war).

NOTABLE CORRELATION INSIGHTS FROM REAL DATA:
  VOO  ↔ QQQ:  +0.930  high — QQQ is a concentrated version of VOO
  VOO  ↔ VEA:  +0.853  high — global equities move together
  TLT  ↔ VOO:  -0.183  NEGATIVE — TLT rises when stocks fall
  IEF  ↔ VOO:  -0.155  NEGATIVE — same effect, shorter duration
  GLD  ↔ VOO:  +0.055  near-zero — gold is a true diversifier
  BND  ↔ TLT:  +0.806  high — both government bonds
  XLE  ↔ BND:  -0.028  near-zero — energy decoupled from bonds

GBM TECHNICAL NOTE:
  diffusion = Z_corr[i]  NOT  sigma_i * Z_corr[i]
  Cholesky L already encodes sigma_daily in its diagonal (L[i,i] ≈ sigma_daily[i]).
  Multiplying by sigma_i again would square the volatility, producing
  unrealistically flat price paths. This bug was found and fixed in testing.
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────
#  TICKER ORDER  (preserved throughout — do not reorder)
# ─────────────────────────────────────────────────────────────

TICKERS = [
    "VOO", "BND", "BNDX", "GLD", "IEMG", "SCHP", "VEA", "VNQ",
    "QQQ", "IWM", "XLV", "XLP", "XLE", "TLT", "IEF", "LQD",
]

# ─────────────────────────────────────────────────────────────
#  CALIBRATED PARAMETERS  (computed from real data, not invented)
# ─────────────────────────────────────────────────────────────

# Annualized expected log returns  (daily mean × 252)
ANNUAL_MU = {
    "VOO":  0.133488,  "BND":  0.019297,  "BNDX": 0.022782,
    "GLD":  0.077948,  "IEMG": 0.063435,  "SCHP": 0.020568,
    "VEA":  0.078631,  "VNQ":  0.065187,  "QQQ":  0.182667,
    "IWM":  0.097379,  "XLV":  0.109699,  "XLP":  0.083095,
    "XLE":  0.061688,  "TLT":  0.004861,  "IEF":  0.012981,
    "LQD":  0.028668,
}

# Annualized volatility  (daily std × √252)
ANNUAL_SIGMA = {
    "VOO":  0.170913,  "BND":  0.051166,  "BNDX": 0.038816,
    "GLD":  0.162821,  "IEMG": 0.200776,  "SCHP": 0.055212,
    "VEA":  0.169861,  "VNQ":  0.197755,  "QQQ":  0.211087,
    "IWM":  0.217786,  "XLV":  0.164530,  "XLP":  0.141686,
    "XLE":  0.281013,  "TLT":  0.145026,  "IEF":  0.064738,
    "LQD":  0.080449,
}

# Liquidity scores 0–1  (log-normalized avg daily dollar volume)
# QQQ = 1.0 (most liquid), SCHP = 0.0 (least liquid in this set)
LIQUIDITY = {
    "VOO":  0.6076,  "BND":  0.3028,  "BNDX": 0.0861,
    "GLD":  0.6243,  "IEMG": 0.3976,  "SCHP": 0.0000,
    "VEA":  0.3637,  "VNQ":  0.3128,  "QQQ":  1.0000,
    "IWM":  0.8302,  "XLV":  0.5219,  "XLP":  0.4587,
    "XLE":  0.5581,  "TLT":  0.6296,  "IEF":  0.3926,
    "LQD":  0.5882,
}

# Sector classification  (drives QUBO sector-level guardrails)
SECTORS = {
    "VOO":  "US Equity",
    "BND":  "US Fixed Income",
    "BNDX": "International Fixed Income",
    "GLD":  "Commodities",
    "IEMG": "Emerging Market Equity",
    "SCHP": "US Inflation-Protected Fixed Income",
    "VEA":  "Developed Market Equity",
    "VNQ":  "Real Estate",
    "QQQ":  "US Equity Technology",
    "IWM":  "US Equity Small Cap",
    "XLV":  "US Equity Healthcare",
    "XLP":  "US Equity Consumer Staples",
    "XLE":  "US Equity Energy",
    "TLT":  "US Long-Duration Fixed Income",
    "IEF":  "US Medium-Duration Fixed Income",
    "LQD":  "US Corporate Fixed Income",
}

# Per-ETF weight bounds for a balanced portfolio
# Tighter caps on high-vol and near-duplicate assets
WEIGHT_BOUNDS = {
    "VOO":  {"min": 0.03, "max": 0.25},  # core holding — allow meaningful weight
    "BND":  {"min": 0.03, "max": 0.20},  # bond anchor
    "BNDX": {"min": 0.03, "max": 0.15},  # complement to BND
    "GLD":  {"min": 0.03, "max": 0.10},  # hedge — never large
    "IEMG": {"min": 0.03, "max": 0.15},  # higher risk — capped
    "SCHP": {"min": 0.03, "max": 0.15},  # inflation sleeve
    "VEA":  {"min": 0.03, "max": 0.20},  # international diversifier
    "VNQ":  {"min": 0.03, "max": 0.10},  # real estate — rate sensitive
    "QQQ":  {"min": 0.03, "max": 0.15},  # 0.93 corr with VOO — keep tight
    "IWM":  {"min": 0.03, "max": 0.15},  # small-cap factor
    "XLV":  {"min": 0.03, "max": 0.15},  # defensive sector
    "XLP":  {"min": 0.03, "max": 0.12},  # defensive sector
    "XLE":  {"min": 0.03, "max": 0.10},  # highest vol — tight cap
    "TLT":  {"min": 0.03, "max": 0.15},  # long duration — rate sensitive
    "IEF":  {"min": 0.03, "max": 0.15},  # medium duration
    "LQD":  {"min": 0.03, "max": 0.15},  # corporate credit
}

# Broad asset-class grouping (drives QUBO equity/fixed-income cap penalties)
# Equity (8): VOO, IEMG, VEA, QQQ, IWM, XLV, XLP, XLE
# Fixed Income (6): BND, BNDX, SCHP, TLT, IEF, LQD
# Alternative (1): GLD      Real Assets (1): VNQ
ASSET_CLASS = {
    "VOO":  "Equity",       "BND":  "Fixed Income", "BNDX": "Fixed Income",
    "GLD":  "Alternative",  "IEMG": "Equity",       "SCHP": "Fixed Income",
    "VEA":  "Equity",       "VNQ":  "Real Assets",  "QQQ":  "Equity",
    "IWM":  "Equity",       "XLV":  "Equity",       "XLP":  "Equity",
    "XLE":  "Equity",       "TLT":  "Fixed Income", "IEF":  "Fixed Income",
    "LQD":  "Fixed Income",
}

# Sector max weights  (enforced via QUBO sector penalty)
SECTOR_MAX_WEIGHTS = {
    "US Equity":                           0.25,
    "US Equity Technology":                0.15,
    "US Equity Small Cap":                 0.15,
    "US Equity Healthcare":                0.15,
    "US Equity Consumer Staples":          0.12,
    "US Equity Energy":                    0.10,
    "Developed Market Equity":             0.20,
    "Emerging Market Equity":              0.15,
    "US Fixed Income":                     0.20,
    "International Fixed Income":          0.15,
    "US Inflation-Protected Fixed Income": 0.15,
    "US Long-Duration Fixed Income":       0.15,
    "US Medium-Duration Fixed Income":     0.15,
    "US Corporate Fixed Income":           0.15,
    "Commodities":                         0.10,
    "Real Estate":                         0.10,
}

# ETF display names
ETF_NAMES = {
    "VOO":  "Vanguard S&P 500 ETF",
    "BND":  "Vanguard Total Bond Market ETF",
    "BNDX": "Vanguard Total International Bond ETF",
    "GLD":  "SPDR Gold Shares ETF",
    "IEMG": "iShares Core MSCI Emerging Markets ETF",
    "SCHP": "Schwab US TIPS ETF",
    "VEA":  "Vanguard FTSE Developed Markets ETF",
    "VNQ":  "Vanguard Real Estate ETF",
    "QQQ":  "Invesco Nasdaq-100 ETF",
    "IWM":  "iShares Russell 2000 ETF",
    "XLV":  "Health Care Select Sector SPDR",
    "XLP":  "Consumer Staples Select Sector SPDR",
    "XLE":  "Energy Select Sector SPDR",
    "TLT":  "iShares 20+ Year Treasury Bond ETF",
    "IEF":  "iShares 7-10 Year Treasury Bond ETF",
    "LQD":  "iShares Investment Grade Corporate Bond ETF",
}

# ─────────────────────────────────────────────────────────────
#  CORRELATION MATRIX  (16×16, from 3,293 days of real data)
# ─────────────────────────────────────────────────────────────
#  Row/column order matches TICKERS list above.
#  Key relationships:
#    TLT ↔ VOO = -0.183  only negative equity correlation in set
#    QQQ ↔ VOO = +0.930  very high — weight-cap enforces diversification
#    GLD ↔ VOO = +0.055  near-zero — true diversifier
#    XLE ↔ BND = -0.028  energy decoupled from bonds

CORRELATION_MATRIX = np.array([
 #   VOO      BND      BNDX     GLD      IEMG     SCHP     VEA      VNQ      QQQ      IWM      XLV      XLP      XLE      TLT      IEF      LQD
 [ 1.000,  0.107,  0.105,  0.055,  0.754,  0.026,  0.853,  0.713,  0.930,  0.866,  0.783,  0.684,  0.607, -0.183, -0.155,  0.263], # VOO
 [ 0.107,  1.000,  0.730,  0.316,  0.137,  0.767,  0.162,  0.290,  0.107,  0.105,  0.096,  0.164, -0.028,  0.806,  0.861,  0.876], # BND
 [ 0.105,  0.730,  1.000,  0.271,  0.120,  0.583,  0.129,  0.269,  0.112,  0.101,  0.097,  0.139, -0.055,  0.652,  0.710,  0.651], # BNDX
 [ 0.055,  0.316,  0.271,  1.000,  0.198,  0.349,  0.182,  0.128,  0.067,  0.065,  0.031,  0.070,  0.052,  0.257,  0.335,  0.294], # GLD
 [ 0.754,  0.137,  0.120,  0.198,  1.000,  0.073,  0.855,  0.539,  0.723,  0.691,  0.547,  0.469,  0.514, -0.114, -0.079,  0.251], # IEMG
 [ 0.026,  0.767,  0.583,  0.349,  0.073,  1.000,  0.093,  0.203,  0.034,  0.056,  0.008,  0.045,  0.050,  0.745,  0.797,  0.696], # SCHP
 [ 0.853,  0.162,  0.129,  0.182,  0.855,  0.093,  1.000,  0.652,  0.762,  0.795,  0.670,  0.594,  0.597, -0.137, -0.089,  0.294], # VEA
 [ 0.713,  0.290,  0.269,  0.128,  0.539,  0.203,  0.652,  1.000,  0.566,  0.701,  0.625,  0.668,  0.469,  0.046,  0.096,  0.395], # VNQ
 [ 0.930,  0.107,  0.112,  0.067,  0.723,  0.034,  0.762,  0.566,  1.000,  0.773,  0.670,  0.536,  0.426, -0.127, -0.109,  0.250], # QQQ
 [ 0.866,  0.105,  0.101,  0.065,  0.691,  0.056,  0.795,  0.701,  0.773,  1.000,  0.664,  0.529,  0.625, -0.153, -0.127,  0.256], # IWM
 [ 0.783,  0.096,  0.097,  0.031,  0.547,  0.008,  0.670,  0.625,  0.670,  0.664,  1.000,  0.689,  0.453, -0.137, -0.102,  0.203], # XLV
 [ 0.684,  0.164,  0.139,  0.070,  0.469,  0.045,  0.594,  0.668,  0.536,  0.529,  0.689,  1.000,  0.405, -0.085, -0.041,  0.231], # XLP
 [ 0.607, -0.028, -0.055,  0.052,  0.514,  0.050,  0.597,  0.469,  0.426,  0.625,  0.453,  0.405,  1.000, -0.241, -0.224,  0.087], # XLE
 [-0.183,  0.806,  0.652,  0.257, -0.114,  0.745, -0.137,  0.046, -0.127, -0.153, -0.137, -0.085, -0.241,  1.000,  0.914,  0.709], # TLT
 [-0.155,  0.861,  0.710,  0.335, -0.079,  0.797, -0.089,  0.096, -0.109, -0.127, -0.102, -0.041, -0.224,  0.914,  1.000,  0.729], # IEF
 [ 0.263,  0.876,  0.651,  0.294,  0.251,  0.696,  0.294,  0.395,  0.250,  0.256,  0.203,  0.231,  0.087,  0.709,  0.729,  1.000], # LQD
])


# ─────────────────────────────────────────────────────────────
#  COVARIANCE MATRIX  (derived — Σ[i,j] = ρ[i,j] × σ[i] × σ[j])
# ─────────────────────────────────────────────────────────────

def _build_covariance() -> np.ndarray:
    sigmas = np.array([ANNUAL_SIGMA[t] for t in TICKERS])
    return CORRELATION_MATRIX * np.outer(sigmas, sigmas)

COVARIANCE_MATRIX = _build_covariance()


# ─────────────────────────────────────────────────────────────
#  GBM PRICE SIMULATOR
# ─────────────────────────────────────────────────────────────

def _simulate_prices(n_days: int, seed: int) -> pd.DataFrame:
    """
    Simulate 16 correlated ETF price paths via Multivariate GBM.

    All prices start at $100. Statistical behavior (drift, vol,
    correlations) matches real ETFs. Actual values are synthetic.

    Critical implementation note:
      diffusion = Z_corr[i]  — NOT sigma_i * Z_corr[i]
      Z_corr = L @ Z already carries correct per-asset volatility
      because L[i,i] ≈ sigma_daily[i] from the Cholesky factorization.
      Multiplying by sigma_i again squares the volatility (bug verified
      in testing: produced 0.0002 daily std instead of 0.011 for VOO).
    """
    rng = np.random.RandomState(seed)
    n   = len(TICKERS)

    mu_daily    = np.array([ANNUAL_MU[t]    for t in TICKERS]) / 252
    sigma_daily = np.array([ANNUAL_SIGMA[t] for t in TICKERS]) / np.sqrt(252)
    cov_daily   = COVARIANCE_MATRIX / 252

    L = np.linalg.cholesky(cov_daily + 1e-9 * np.eye(n))

    prices    = np.zeros((n_days, n))
    prices[0] = 100.0

    for t in range(1, n_days):
        Z_corr    = L @ rng.standard_normal(n)
        drift     = mu_daily - 0.5 * sigma_daily ** 2
        prices[t] = prices[t-1] * np.exp(drift + Z_corr)

    dates = pd.bdate_range(end="2025-12-31", periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=TICKERS)


def _simulate_volumes(prices: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Simulate daily volumes log-normally around real average dollar volumes.
    Calibrated so avg(volume × price) ≈ real ADDV per ETF.
    """
    rng = np.random.RandomState(seed + 1000)
    n_days = len(prices)

    # Target avg daily share volume (ADDV / avg_synthetic_price ≈ ADDV / 100)
    target_vol = {
        "VOO":  15_000_000,  "BND":   7_000_000,  "BNDX":    900_000,
        "GLD":  10_000_000,  "IEMG":  8_000_000,  "SCHP":    600_000,
        "VEA":   7_000_000,  "VNQ":   4_500_000,  "QQQ":  50_000_000,
        "IWM":  30_000_000,  "XLV":  12_000_000,  "XLP":   8_000_000,
        "XLE":  30_000_000,  "TLT":  20_000_000,  "IEF":  10_000_000,
        "LQD":  20_000_000,
    }

    volumes = {}
    for t in TICKERS:
        avg  = target_vol[t]
        mean = np.log(avg) - 0.5 * 0.6 ** 2
        volumes[t] = rng.lognormal(mean=mean, sigma=0.6, size=n_days).astype(int)

    return pd.DataFrame(volumes, index=prices.index)


# ─────────────────────────────────────────────────────────────
#  PUBLIC INTERFACE
# ─────────────────────────────────────────────────────────────

def generate_asset_universe(n_days: int = 756, seed: int = 42) -> dict:
    """
    Generate the complete 16-ETF synthetic universe for the pipeline.

    This is the single entry point called by main.py and the QUBO builder.

    Args:
        n_days: trading days to simulate (default 756 = 3 years)
        seed:   random seed for full reproducibility (default 42)

    Returns dict with all keys the pipeline expects:
        price_history   DataFrame [n_days × 16]
        volumes         DataFrame [n_days × 16]
        metadata        list of 16 asset dicts
        sector_map      {index: sector} for QUBO builder
        sector_limits   {sector: max_weight} for QUBO penalty
        cov_matrix      16×16 annual covariance (numpy array)
        corr_matrix     16×16 correlation (numpy array)
        mu              array[16] of annual expected returns
        sigma           array[16] of annual volatilities
        liquidity       array[16] of liquidity scores 0-1
        n_assets        16
        tickers         list of 16 ticker strings
    """
    prices  = _simulate_prices(n_days, seed)
    volumes = _simulate_volumes(prices, seed)

    metadata = [
        {
            "ticker":      t,
            "name":        ETF_NAMES[t],
            "sector":      SECTORS[t],
            "asset_class": ASSET_CLASS[t],
            "mu":          ANNUAL_MU[t],
            "sigma":       ANNUAL_SIGMA[t],
            "S0":          100.0,
            "min_weight":  WEIGHT_BOUNDS[t]["min"],
            "max_weight":  WEIGHT_BOUNDS[t]["max"],
            "liquidity":   LIQUIDITY[t],
        }
        for t in TICKERS
    ]

    equity_indices = [i for i, t in enumerate(TICKERS) if ASSET_CLASS[t] == "Equity"]
    fixed_indices  = [i for i, t in enumerate(TICKERS) if ASSET_CLASS[t] == "Fixed Income"]

    return {
        "price_history":    prices,
        "volumes":          volumes,
        "metadata":         metadata,
        "sector_map":       {i: SECTORS[t] for i, t in enumerate(TICKERS)},
        "sector_limits":    SECTOR_MAX_WEIGHTS,
        "asset_class_map":  {i: ASSET_CLASS[t] for i, t in enumerate(TICKERS)},
        "equity_indices":   equity_indices,
        "fixed_indices":    fixed_indices,
        "weight_bounds":    {i: WEIGHT_BOUNDS[t] for i, t in enumerate(TICKERS)},
        "cov_matrix":       COVARIANCE_MATRIX,
        "corr_matrix":      CORRELATION_MATRIX,
        "mu":               np.array([ANNUAL_MU[t]    for t in TICKERS]),
        "sigma":            np.array([ANNUAL_SIGMA[t] for t in TICKERS]),
        "liquidity":        np.array([LIQUIDITY[t]    for t in TICKERS]),
        "n_assets":         len(TICKERS),
        "tickers":          TICKERS,
    }


# ─────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────

def validate(n_days: int = 756, seed: int = 42) -> None:
    """
    Verify simulated statistics match calibrated parameters.
    Run this after any change to confirm synthetic data is valid.
    """
    universe = generate_asset_universe(n_days=n_days, seed=seed)
    prices   = universe["price_history"]
    log_ret  = np.log(prices / prices.shift(1)).dropna()
    sim_mu   = log_ret.mean() * 252
    sim_sig  = log_ret.std()  * np.sqrt(252)
    sim_corr = log_ret.corr()

    print("=" * 70)
    print("  SYNTHETIC DATA VALIDATION — 16 ETFs")
    print("=" * 70)
    print(f"\n{'Ticker':<6} {'Target μ':>9} {'Simul μ':>9} {'Δμ':>7} "
          f"{'Target σ':>9} {'Simul σ':>9} {'Δσ':>7}")
    print("-" * 65)
    for t in TICKERS:
        dm = sim_mu[t]  - ANNUAL_MU[t]
        ds = sim_sig[t] - ANNUAL_SIGMA[t]
        print(f"{t:<6} {ANNUAL_MU[t]:>9.4f} {sim_mu[t]:>9.4f} {dm:>+7.4f} "
              f"{ANNUAL_SIGMA[t]:>9.4f} {sim_sig[t]:>9.4f} {ds:>+7.4f}")

    target_corr = pd.DataFrame(CORRELATION_MATRIX, index=TICKERS, columns=TICKERS)
    diff = (sim_corr - target_corr).abs()
    mask = ~np.eye(len(TICKERS), dtype=bool)
    max_diff = diff.values[mask].max()
    avg_diff = diff.values[mask].mean()
    print(f"\nCorrelation accuracy:")
    print(f"  Max off-diagonal difference: {max_diff:.4f}  (target < 0.10)")
    print(f"  Avg off-diagonal difference: {avg_diff:.4f}  (target < 0.05)")
    print(f"\nDataset: {n_days} trading days, "
          f"{prices.index[0].date()} to {prices.index[-1].date()}, "
          f"seed={seed}")
    print()


if __name__ == "__main__":
    validate()
    u = generate_asset_universe()
    print("Price history shape:", u["price_history"].shape)
    print("\nFirst 3 rows:")
    print(u["price_history"].head(3).round(2).to_string())
