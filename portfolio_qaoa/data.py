"""Synthetic 6-asset, 4-factor instance generator.

Everything here is invented, not sourced from real markets: mu, Sigma and the
factor loadings describe one made-up instance used to exercise the QAOA
pipeline. See README "Honesty requirements" -- this is evidence about
mechanism, not a market call.

Deterministic given a seed: same seed -> bit-identical mu, Sigma, every time.
"""
import numpy as np

ASSET_NAMES = ["Fin-A", "Tech-B", "Bond-G", "Bond-H", "Gold", "Oil-X"]
FACTOR_NAMES = ["EQUITY", "RATES", "CREDIT", "COMMODITY"]

# Asset -> asset-class membership (indices into ASSET_NAMES).
CLASSES = {
    "equity": [0, 1],
    "bonds": [2, 3],
    "alt": [4, 5],
}

# Guardrails named in the spec: equity <= 70%, bonds >= 20%. The "alt" class
# (gold / oil) is left unconstrained (cap=1.0, floor=0.0 by default in cost.py).
CAPS = {"equity": 0.70}
FLOORS = {"bonds": 0.20}

N_ASSETS = len(ASSET_NAMES)
N_FACTORS = len(FACTOR_NAMES)

# Each asset's primary ("home") factor: equities load on EQUITY, bonds on
# RATES (with secondary CREDIT exposure), alts on COMMODITY.
_HOME_FACTOR = [0, 0, 1, 1, 3, 3]

# Annualized factor volatilities and risk premia, in the same order as
# FACTOR_NAMES: [EQUITY, RATES, CREDIT, COMMODITY].
_FACTOR_VOL = np.array([0.16, 0.05, 0.07, 0.18])
_FACTOR_PREMIUM = np.array([0.065, 0.010, 0.018, 0.028])

# Idiosyncratic (non-factor) volatility per asset -- bonds are quiet,
# equities and commodities are noisier.
_IDIO_VOL = np.array([0.10, 0.12, 0.020, 0.025, 0.14, 0.20])


def generate_instance(seed=0):
    """Build one synthetic (mu, Sigma) instance from a 4-factor model.

    Returns
    -------
    mu : (n,) expected excess returns
    Sigma : (n,n) symmetric PSD covariance matrix
    names : list[str] asset names
    classes : dict[str, list[int]] asset-class membership
    caps : dict[str, float] per-class weight caps
    floors : dict[str, float] per-class weight floors
    """
    rng = np.random.default_rng(seed)
    n, nf = N_ASSETS, N_FACTORS

    # Factor loading matrix B (n x nf): each asset loads strongly on its home
    # factor plus small cross-loadings on the rest, bonds carry secondary
    # CREDIT exposure (spread risk).
    B = rng.normal(0.0, 0.08, size=(n, nf))
    for i, f in enumerate(_HOME_FACTOR):
        B[i, f] = 1.0 + rng.normal(0.0, 0.05)
    B[2, 2] += 0.30 + rng.normal(0.0, 0.05)  # Bond-G credit exposure
    B[3, 2] += 0.35 + rng.normal(0.0, 0.05)  # Bond-H credit exposure

    F = np.diag(_FACTOR_VOL ** 2)
    idio_alpha = rng.normal(0.0, 0.01, size=n)

    Sigma = B @ F @ B.T + np.diag(_IDIO_VOL ** 2)
    Sigma = 0.5 * (Sigma + Sigma.T)  # symmetrize away float round-off

    mu = B @ _FACTOR_PREMIUM + idio_alpha

    return mu, Sigma, list(ASSET_NAMES), dict(CLASSES), dict(CAPS), dict(FLOORS)
