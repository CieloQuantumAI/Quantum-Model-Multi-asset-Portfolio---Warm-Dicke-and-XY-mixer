"""
portfolio/metrics.py
====================
Reported metrics. None of these is ever a selection criterion — selection is
always on `ObjectiveSpec.cost`.

The compounding bug this module fixes
-------------------------------------
The original notebook computed cumulative wealth as `(1 + log_ret).cumprod()`.
That treats a log return as a simple return. For log returns, wealth is

    W_t = exp( sum_{s<=t} r_s )

Measured on the 16-asset universe, QQQ over 756 days:

    (1 + logret).cumprod()   -> 1.5729     <- notebook
    exp(logret.cumsum())     -> 1.6852     <- correct
    actual price ratio       -> 1.6852     <- matches the correct form exactly

A 6.7% understatement of total growth, and max drawdown off by ~0.8pp
(-24.13% vs -23.36%). Silent, and it made the classical baseline look worse than
it is. Use `cumulative_wealth()` and nothing else.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from portfolio.objective import ObjectiveSpec


# ── return series helpers ───────────────────────────────────────────────────

def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns. Index aligned to prices, first row dropped."""
    return np.log(prices / prices.shift(1)).dropna()


def cumulative_wealth(log_ret: pd.Series | pd.DataFrame,
                      start: float = 1.0) -> pd.Series | pd.DataFrame:
    """
    Wealth path from LOG returns: W_t = start * exp(cumsum(r)).

    Do not use (1 + r).cumprod() on log returns. See the module docstring.
    """
    return start * np.exp(log_ret.cumsum())


def portfolio_log_returns(log_ret: pd.DataFrame, w: np.ndarray) -> pd.Series:
    """
    Portfolio log return series for fixed weights.

    Note the approximation: a portfolio of assets is a weighted sum of SIMPLE
    returns, not of log returns. We therefore convert to simple, aggregate, and
    convert back. At daily frequency the difference is small but it is free to
    do correctly.
    """
    simple = np.expm1(log_ret)
    port_simple = simple.to_numpy() @ np.asarray(w, dtype=float)
    return pd.Series(np.log1p(port_simple), index=log_ret.index, name="portfolio")


def max_drawdown(log_ret: pd.Series) -> float:
    """Worst peak-to-trough decline of the wealth path. Negative number."""
    wealth = cumulative_wealth(log_ret)
    return float((wealth / wealth.cummax() - 1.0).min())


def annualised(log_ret: pd.Series, periods_per_year: int = 252) -> Dict[str, float]:
    """Annualised geometric return and volatility from a daily log-return series."""
    n = len(log_ret)
    if n == 0:
        return {"return": float("nan"), "volatility": float("nan")}
    total = float(log_ret.sum())
    return {
        "return": float(np.expm1(total * periods_per_year / n)),
        "volatility": float(log_ret.std(ddof=1) * np.sqrt(periods_per_year)),
    }


def turnover(w_new: np.ndarray, w_old: np.ndarray) -> float:
    """One-way turnover: half the sum of absolute weight changes."""
    return float(np.abs(np.asarray(w_new) - np.asarray(w_old)).sum() / 2.0)


def herfindahl(w: np.ndarray) -> float:
    """Concentration. 1/K for equal weights on K assets, 1.0 for a single asset."""
    w = np.asarray(w, dtype=float)
    return float((w ** 2).sum())


def risk_contributions(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """Fractional contribution of each asset to total portfolio volatility."""
    w = np.asarray(w, dtype=float)
    vol = float(np.sqrt(max(w @ Sigma @ w, 0.0)))
    if vol <= 0:
        return np.zeros_like(w)
    return w * (Sigma @ w) / (vol ** 2)


# ── the scorecard ───────────────────────────────────────────────────────────

@dataclass
class Scorecard:
    label: str
    cost: float
    expected_return: float
    volatility: float
    sharpe: float
    n_held: int
    held: tuple
    weights: np.ndarray
    concentration: float
    turnover_vs_equal: float
    class_weights: Dict[str, float]
    violations: list
    feasible: bool
    approx_ratio: float = float("nan")
    inner_solves: int = 0
    wall_clock: float = 0.0

    def row(self) -> dict:
        d = asdict(self)
        d.pop("weights")
        d["held"] = " ".join(self.held)
        d["violations"] = "; ".join(self.violations) if self.violations else ""
        d["class_weights"] = " ".join(f"{k[:4]}={v:.0%}" for k, v in self.class_weights.items())
        return d


def score(spec: ObjectiveSpec, w: np.ndarray, label: str,
          best_cost: Optional[float] = None,
          inner_solves: int = 0, wall_clock: float = 0.0,
          tol: float = 1e-6) -> Scorecard:
    """
    Build a full scorecard for a weight vector.

    `approx_ratio` is cost / best_cost, so 1.0 is optimal and larger is worse.
    Costs here can be negative, so the ratio is only meaningful alongside the
    raw cost — both are reported.
    """
    w = np.asarray(w, dtype=float)
    held_idx = [i for i in range(spec.n) if w[i] > tol]
    viol = spec.check_weights(w, subset=held_idx if held_idx else None, tol=tol)
    c = spec.cost(w)
    return Scorecard(
        label=label,
        cost=c,
        expected_return=spec.portfolio_return(w),
        volatility=spec.portfolio_vol(w),
        sharpe=spec.sharpe(w),
        n_held=len(held_idx),
        held=tuple(spec._name(i) for i in held_idx),
        weights=w,
        concentration=herfindahl(w),
        turnover_vs_equal=turnover(w, np.ones(spec.n) / spec.n),
        class_weights=spec.class_weights(w),
        violations=viol,
        feasible=not viol,
        approx_ratio=(c / best_cost) if best_cost not in (None, 0) else float("nan"),
        inner_solves=inner_solves,
        wall_clock=wall_clock,
    )


def scorecards_to_frame(cards: Sequence[Scorecard]) -> pd.DataFrame:
    return pd.DataFrame([c.row() for c in cards])


__all__ = [
    "log_returns", "cumulative_wealth", "portfolio_log_returns", "max_drawdown",
    "annualised", "turnover", "herfindahl", "risk_contributions",
    "Scorecard", "score", "scorecards_to_frame",
]
