"""
portfolio/objective.py
======================
THE single definition of the objective and the constraints.

Everything imports this module: the classical benchmark suite, the notebook, and
qaoa/cost.py. Nothing else is permitted to define a cost function.

Why this file is not optional
-----------------------------
The first version of the classical benchmark selected subsets by MAXIMUM SHARPE
while the quantum model minimised -mu'w + lambda*sqrt(w'Sigma w). Measured over
all 12,870 subsets at n=16 with identical inner weights, those two criteria share
ZERO of their top 25 subsets. The benchmark was answering a different question
than the model, and nothing in the code made that visible.

The fix is structural, not procedural: one module, imported everywhere. If two
pipelines can define the objective independently, they will drift.

Rule for callers
----------------
Select by `cost`. Report Sharpe, return and volatility as metrics. Never select
on Sharpe, and never select on P(optimum) — see the model spec's selection rule.

Two risk conventions
--------------------
  RiskMode.VOLATILITY : cost = -mu'w + lambda * sqrt(w'Sigma w)     (model spec)
  RiskMode.VARIANCE   : cost = -mu'w + lambda_tilde * w'Sigma w     (hardware form)

The spec flags the switch to the variance form as mandatory before any hardware
run, because compiling to Z_i / Z_iZ_j rotations requires a quadratic cost and
sqrt() is not quadratic. `calibrate_variance_lambda()` re-tunes lambda_tilde so
the ranking of top portfolios is preserved, and reports the Kendall-tau the spec
asks for. Do not eyeball this — run it and record the number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.guardrails import (
    CLASS_GUARDRAILS,
    CLASS_ORDER,
    class_weight_matrix,
    make_feasible_fn,
    to_count_bounds,
)


class RiskMode:
    VOLATILITY = "volatility"
    VARIANCE = "variance"


def turnover(w_new, w_old) -> float:
    """
    One-way turnover: half the sum of absolute weight changes. Zero if the two
    portfolios are identical, 1.0 for a complete rebuild (e.g. w_old all in
    asset A, w_new all in asset B).

    Single definition, imported by both ObjectiveSpec.transaction_cost/
    cost_batch (the optimizer's own accounting) and portfolio.metrics (pure
    reporting) — the same "one function, everyone imports it" rule this
    module's docstring already states for `cost` applies here: two
    independent turnover formulas is exactly the kind of drift that caused the
    Sharpe-vs-cost selection bug this file exists to prevent.
    """
    return float(np.abs(np.asarray(w_new, dtype=float) - np.asarray(w_old, dtype=float)).sum() / 2.0)


@dataclass
class ObjectiveSpec:
    """Problem definition. Immutable in spirit — build one and pass it around."""

    mu: np.ndarray                     # (n,) annualised expected returns
    Sigma: np.ndarray                  # (n,n) annualised covariance, symmetric PSD
    lam: float                         # risk aversion (interpretation depends on risk_mode)
    K: int                             # cardinality
    class_groups: Dict[str, List[int]]
    class_guardrails: Dict[str, Tuple[float, float]]
    weight_bounds_lo: np.ndarray       # (n,) per-asset minimum weight IF HELD
    weight_bounds_hi: np.ndarray       # (n,) per-asset maximum weight
    tickers: List[str] = field(default_factory=list)
    risk_mode: str = RiskMode.VOLATILITY
    penalty: float = 0.0               # only used by the equal-weight QAOA cost table
    risk_free: float = 0.045

    # ── added: transaction costs, diversification, liquidity ───────────────
    # All default to "off" (None / 0.0), so every existing caller that builds
    # an ObjectiveSpec without these arguments gets EXACTLY the old cost() —
    # verify.py / verify_bridge.py / verify_classical.py / verify_ksector.py
    # and the existing K=4 sweep are unaffected by this change.
    w_prev: Optional[np.ndarray] = None   # (n,) previously-held weights, or
                                          # None to disable transaction costs
    tx_cost_bps: float = 0.0             # one-way transaction cost, in basis
                                          # points of turnover value (100 = 1%)
    div_lambda: float = 0.0              # diversification (anti-concentration)
                                          # coefficient; penalises sum(w_i^2)
                                          # == the Herfindahl index, a standard
                                          # convex regulariser that pulls the
                                          # optimiser away from concentrated
                                          # portfolios (see diversification_cost)
    max_concentration: Optional[float] = None  # optional HARD cap on
                                          # sum(w_i^2); None disables it.
                                          # Distinct from div_lambda: this is a
                                          # limit (like a guardrail), div_lambda
                                          # is a soft preference (like lam).
    liquidity: Optional[np.ndarray] = None  # (n,) per-asset liquidity score in
                                          # [0, 1]; None disables the liquidity
                                          # floor entirely. Populated
                                          # automatically by from_universe()
                                          # from data.universe_loader's
                                          # `liquidity` field, which existed in
                                          # the data layer but was unused
                                          # downstream until now.
    min_liquidity: float = 0.0           # portfolio-level floor on the
                                          # weighted-average liquidity score.
                                          # Follows the SAME pattern as
                                          # class_guardrails: a HARD constraint
                                          # in the continuous Allocator, a soft
                                          # quadratic penalty (using `penalty`)
                                          # in the QAOA equal-weight cost table.

    # derived, filled in __post_init__
    n: int = field(init=False)
    class_matrix: np.ndarray = field(init=False)
    class_names: List[str] = field(init=False)
    class_count_bounds: Dict[str, Tuple[int, int]] = field(init=False)

    def __post_init__(self):
        self.mu = np.asarray(self.mu, dtype=float)
        self.Sigma = np.asarray(self.Sigma, dtype=float)
        self.n = len(self.mu)
        if self.Sigma.shape != (self.n, self.n):
            raise ValueError("Sigma shape does not match mu")
        self.Sigma = 0.5 * (self.Sigma + self.Sigma.T)
        min_eig = float(np.linalg.eigvalsh(self.Sigma).min())
        if min_eig < -1e-10:
            raise ValueError(f"Sigma is not PSD (min eigenvalue {min_eig:.3e})")
        if self.risk_mode not in (RiskMode.VOLATILITY, RiskMode.VARIANCE):
            raise ValueError(f"unknown risk_mode {self.risk_mode!r}")
        if self.w_prev is not None:
            self.w_prev = np.asarray(self.w_prev, dtype=float)
            if self.w_prev.shape != (self.n,):
                raise ValueError(f"w_prev shape {self.w_prev.shape} != ({self.n},)")
        if self.liquidity is not None:
            self.liquidity = np.asarray(self.liquidity, dtype=float)
            if self.liquidity.shape != (self.n,):
                raise ValueError(f"liquidity shape {self.liquidity.shape} != ({self.n},)")
            if self.min_liquidity > 0 and (self.liquidity.max() < self.min_liquidity):
                raise ValueError(
                    f"min_liquidity={self.min_liquidity} exceeds every asset's own "
                    f"liquidity score (max={self.liquidity.max():.3f}) -- no portfolio "
                    f"could ever satisfy this floor, even holding the single most "
                    f"liquid asset at 100%.")
        self.class_matrix, self.class_names = class_weight_matrix(self.n, self.class_groups)
        self.class_count_bounds = to_count_bounds(self.K, self.class_guardrails)
        self._feasible_bits = make_feasible_fn(
            self.n, self.K, self.class_groups, self.class_guardrails
        )

    # ── constructors ────────────────────────────────────────────────────────

    @classmethod
    def from_universe(cls, u: dict, lam: float = 1.2, K: Optional[int] = None,
                      risk_mode: str = RiskMode.VOLATILITY,
                      penalty: float = 0.0, risk_free: float = 0.045,
                      w_prev: Optional[np.ndarray] = None, tx_cost_bps: float = 0.0,
                      div_lambda: float = 0.0, max_concentration: Optional[float] = None,
                      min_liquidity: float = 0.0) -> "ObjectiveSpec":
        """Build from data.universe_loader.load_universe() output.

        `liquidity` is read from u["liquidity"] automatically whenever present
        -- that field already existed in every universe the data layer
        produces, but nothing downstream consumed it before this. Passing
        min_liquidity > 0 turns on the floor; leaving it at 0 (the default)
        costs nothing and changes no existing behaviour.
        """
        n = u["n_assets"]
        K = int(K if K is not None else u["K"])
        lo = np.array([u["weight_bounds"][i]["min"] for i in range(n)], dtype=float)
        hi = np.array([u["weight_bounds"][i]["max"] for i in range(n)], dtype=float)
        liquidity = u.get("liquidity")
        return cls(
            mu=u["mu"], Sigma=u["cov_matrix"], lam=lam, K=K,
            class_groups=u["class_groups"],
            class_guardrails=u.get("class_guardrails", CLASS_GUARDRAILS),
            weight_bounds_lo=lo, weight_bounds_hi=hi,
            tickers=list(u["tickers"]), risk_mode=risk_mode,
            penalty=penalty, risk_free=risk_free,
            w_prev=w_prev, tx_cost_bps=tx_cost_bps,
            div_lambda=div_lambda, max_concentration=max_concentration,
            liquidity=liquidity, min_liquidity=min_liquidity,
        )

    def with_(self, **kw) -> "ObjectiveSpec":
        """Copy with fields replaced. Use for lambda / risk_mode sweeps."""
        d = dict(
            mu=self.mu, Sigma=self.Sigma, lam=self.lam, K=self.K,
            class_groups=self.class_groups, class_guardrails=self.class_guardrails,
            weight_bounds_lo=self.weight_bounds_lo, weight_bounds_hi=self.weight_bounds_hi,
            tickers=self.tickers, risk_mode=self.risk_mode,
            penalty=self.penalty, risk_free=self.risk_free,
            w_prev=self.w_prev, tx_cost_bps=self.tx_cost_bps,
            div_lambda=self.div_lambda, max_concentration=self.max_concentration,
            liquidity=self.liquidity, min_liquidity=self.min_liquidity,
        )
        d.update(kw)
        return ObjectiveSpec(**d)

    # ── the objective ───────────────────────────────────────────────────────

    def risk(self, w: np.ndarray) -> float:
        """Risk term BEFORE multiplying by lambda. Volatility or variance."""
        v = float(w @ self.Sigma @ w)
        v = max(v, 0.0)
        return np.sqrt(v) if self.risk_mode == RiskMode.VOLATILITY else v

    def transaction_cost(self, w: np.ndarray) -> float:
        """
        tx_cost_bps/1e4 * one-way turnover vs w_prev. Zero if w_prev is None
        (no previous portfolio -- e.g. an initial allocation, not a rebalance)
        or tx_cost_bps == 0 (the default, fully backward compatible).

        Uses the FULL n-length weight vectors, so an asset held in w_prev but
        excluded from the new subset entirely (weight -> 0) is correctly
        counted as a sale -- this is what makes exact-enumeration / rerank
        subset comparisons transaction-cost-aware even though the inner
        (fixed-subset) allocator solve only sees the subset it was given.
        """
        if self.w_prev is None or self.tx_cost_bps == 0.0:
            return 0.0
        return float(self.tx_cost_bps / 1e4 * turnover(w, self.w_prev))

    def diversification_cost(self, w: np.ndarray) -> float:
        """
        div_lambda * sum(w_i^2), i.e. div_lambda * the Herfindahl index
        (portfolio.metrics.herfindahl). A standard convex anti-concentration
        regulariser: it is minimised by equal weighting and maximised by a
        single-asset portfolio, so it pulls the CONTINUOUS allocator's choice
        of weights within a subset away from corner solutions (e.g. one asset
        pinned at its per-asset cap) and toward spreading capital across the
        held names.

        Deliberately NOT included in equal_weight_cost_table: under equal
        weighting sum(w_i^2) = K * (1/K)^2 = 1/K, a constant for fixed K, so it
        cannot affect which SUBSET the QAOA prefers and only adds a global
        offset to every entry of the cost table. This mirrors the existing
        xy_mode cardinality-penalty omission (see equal_weight_cost_table's
        own docstring) -- both are terms that are real but structurally
        constant under the assumption that particular table encodes.
        """
        if self.div_lambda == 0.0:
            return 0.0
        w = np.asarray(w, dtype=float)
        return float(self.div_lambda * (w @ w))

    def portfolio_liquidity(self, w: np.ndarray) -> float:
        """Weighted-average liquidity score, in [0, 1] if w is a valid simplex
        point and self.liquidity in [0, 1]^n. NaN if no liquidity data was
        supplied (there is nothing to average)."""
        if self.liquidity is None:
            return float("nan")
        return float(self.liquidity @ np.asarray(w, dtype=float))

    def liquidity_penalty(self, w: np.ndarray, P: Optional[float] = None) -> float:
        """
        Quadratic shortfall penalty vs. min_liquidity, in the SAME style as the
        class-guardrail penalties: P * max(0, floor - value)^2. Zero if no
        liquidity data, or min_liquidity <= 0 (the defaults).

        This is the QAOA-path / soft-penalty form. For the continuous
        allocator, liquidity is instead a HARD constraint (see allocator.py) --
        exactly the same split that class guardrails already use (hard
        constraint continuously, penalty in the discrete equal-weight table),
        documented in this module's own `cost()` docstring.
        """
        if self.liquidity is None or self.min_liquidity <= 0:
            return 0.0
        P = self.penalty if P is None else P
        shortfall = max(0.0, self.min_liquidity - self.portfolio_liquidity(w))
        return float(P * shortfall ** 2)

    def cost(self, w: np.ndarray) -> float:
        """
        THE objective. Lower is better. This is the number everything selects on.

        Guardrail penalties are NOT included here — for continuous allocation the
        guardrails are hard constraints handled by the solver, so a returned
        portfolio is either feasible or rejected. The penalty form exists only in
        `equal_weight_cost_table` for the QAOA path, where the mixer cannot
        enforce class constraints structurally. Liquidity follows the identical
        split (see liquidity_penalty's docstring).

        Transaction costs and the diversification regulariser DO belong here:
        unlike guardrails/liquidity they are not pass/fail limits, they are
        genuine terms the problem statement asks to be "balanced" against
        return and risk -- exactly like `lam * risk(w)` already is. Both
        default to zero, so cost(w) is byte-identical to before this change
        unless tx_cost_bps/w_prev or div_lambda are explicitly set.
        """
        w = np.asarray(w, dtype=float)
        return float(-self.mu @ w + self.lam * self.risk(w)
                     + self.transaction_cost(w) + self.diversification_cost(w))

    def cost_batch(self, W: np.ndarray) -> np.ndarray:
        """Vectorised cost over a (m, n) matrix of weight vectors."""
        W = np.atleast_2d(np.asarray(W, dtype=float))
        ret = W @ self.mu
        var = np.maximum(np.einsum("ij,jk,ik->i", W, self.Sigma, W), 0.0)
        risk = np.sqrt(var) if self.risk_mode == RiskMode.VOLATILITY else var
        cost = -ret + self.lam * risk
        if self.w_prev is not None and self.tx_cost_bps != 0.0:
            cost = cost + self.tx_cost_bps / 1e4 * 0.5 * np.abs(W - self.w_prev[None, :]).sum(1)
        if self.div_lambda != 0.0:
            cost = cost + self.div_lambda * np.einsum("ij,ij->i", W, W)
        return cost

    # ── reported metrics (never selection criteria) ─────────────────────────

    def portfolio_return(self, w: np.ndarray) -> float:
        return float(self.mu @ np.asarray(w, dtype=float))

    def portfolio_vol(self, w: np.ndarray) -> float:
        w = np.asarray(w, dtype=float)
        return float(np.sqrt(max(w @ self.Sigma @ w, 0.0)))

    def sharpe(self, w: np.ndarray) -> float:
        """Reported for interpretability. NEVER used to select a portfolio."""
        v = self.portfolio_vol(w)
        return float("nan") if v <= 0 else (self.portfolio_return(w) - self.risk_free) / v

    # ── constraints ─────────────────────────────────────────────────────────

    def class_weights(self, w: np.ndarray) -> Dict[str, float]:
        w = np.asarray(w, dtype=float)
        return {c: float(self.class_matrix[j] @ w) for j, c in enumerate(self.class_names)}

    def guardrail_violation(self, w: np.ndarray, tol: float = 1e-8) -> Dict[str, float]:
        """{class: signed excess} for every violated class bound. Empty means feasible."""
        out = {}
        for c, wc in self.class_weights(w).items():
            lo, hi = self.class_guardrails.get(c, (0.0, 1.0))
            if wc > hi + tol:
                out[c] = wc - hi
            elif wc < lo - tol:
                out[c] = wc - lo
        return out

    def feasible_subset(self, subset: Sequence[int]) -> bool:
        """
        Class-count feasibility of a subset (from data.guardrails), AND, if
        liquidity data + a floor are set, liquidity feasibility under EQUAL
        weighting on this subset. Exact under equal weighting and a NECESSARY
        condition under continuous weights -- the allocator is the final word
        either way (see solve()'s liquidity constraint in allocator.py).
        """
        s = 0
        for i in subset:
            s |= (1 << int(i))
        if not bool(self._feasible_bits(s)):
            return False
        if self.liquidity is not None and self.min_liquidity > 0:
            idx = list(subset)
            avg_liq = float(self.liquidity[idx].mean())
            if avg_liq < self.min_liquidity - 1e-9:
                return False
        return True

    def feasible_bits(self, s: int) -> bool:
        return bool(self._feasible_bits(s))

    def check_weights(self, w: np.ndarray, subset: Optional[Sequence[int]] = None,
                      tol: float = 1e-6) -> List[str]:
        """Return a list of constraint violations. Empty list means fully feasible."""
        w = np.asarray(w, dtype=float)
        errs = []
        if abs(w.sum() - 1.0) > tol:
            errs.append(f"sum(w) = {w.sum():.9f}, expected 1")
        if (w < -tol).any():
            errs.append("negative weights")
        held = np.nonzero(w > tol)[0]
        if len(held) > self.K:
            errs.append(f"cardinality {len(held)} > K = {self.K}")
        if subset is not None:
            off = [i for i in range(self.n) if i not in set(subset) and w[i] > tol]
            if off:
                errs.append(f"weight on assets outside the subset: {off}")
        for i in held:
            if w[i] > self.weight_bounds_hi[i] + tol:
                errs.append(f"{self._name(i)} weight {w[i]:.4f} > cap {self.weight_bounds_hi[i]:.4f}")
            if w[i] < self.weight_bounds_lo[i] - tol:
                errs.append(f"{self._name(i)} weight {w[i]:.4f} < floor {self.weight_bounds_lo[i]:.4f}")
        for c, ex in self.guardrail_violation(w, tol).items():
            errs.append(f"class {c} out of bounds by {ex:+.4f}")
        if self.liquidity is not None and self.min_liquidity > 0:
            pl = self.portfolio_liquidity(w)
            if pl < self.min_liquidity - tol:
                errs.append(f"portfolio liquidity {pl:.4f} < floor {self.min_liquidity:.4f}")
        if self.max_concentration is not None:
            conc = float(w @ w)
            if conc > self.max_concentration + tol:
                errs.append(f"concentration (sum w_i^2) {conc:.4f} > cap {self.max_concentration:.4f}")
        return errs

    def _name(self, i: int) -> str:
        return self.tickers[i] if i < len(self.tickers) else f"asset{i}"

    # ── the QAOA path: Algorithm 1 equal-weight cost table ──────────────────

    def equal_weight_cost_table(self, xy_mode: bool = True,
                                penalty: Optional[float] = None,
                                sentinel: float = 3.0) -> np.ndarray:
        """
        Algorithm 1 of the model specification, vectorised over all 2^n states.

        This is the ONLY thing qaoa/cost.py should call. It uses the same mu,
        Sigma, lambda, risk_mode and guardrails as the continuous objective, so
        the two halves of the hybrid pipeline cannot drift apart.

        xy_mode=True deletes the cardinality penalty, because the XY mixer plus a
        Dicke start conserves Hamming weight structurally. Class guardrails keep
        their penalties: the ring mixer does NOT conserve per-class counts.

        Transaction costs flow through automatically via cost_batch(W) (they
        vary by subset -- which assets get sold vs. kept -- so they belong in
        the objective everywhere, like lam*risk). Diversification also flows
        through cost_batch, but is provably a CONSTANT div_lambda/K over every
        weight-K row (sum(w_i^2) = K*(1/K)^2 = 1/K under equal weighting), so
        while it is technically computed here, it cannot change which subset
        the QAOA prefers -- only equal_weights() at the continuous allocator
        layer sees it do real work. Liquidity does NOT flow through cost_batch
        (it follows the class-guardrail split: hard constraint continuously,
        penalty here) and is added explicitly below.
        """
        n = self.n
        if n > 24:
            raise MemoryError(f"dense table for n={n} needs {2**n:,} entries; "
                              f"use the K-sector backend")
        P = self.penalty if penalty is None else penalty
        states = np.arange(1 << n, dtype=np.int64)
        bits = ((states[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        k = bits.sum(1)

        with np.errstate(divide="ignore", invalid="ignore"):
            W = bits / k[:, None]
        W[k == 0] = 0.0

        cost = self.cost_batch(W)
        if not xy_mode:
            cost = cost + P * (k - self.K) ** 2

        CW = W @ self.class_matrix.T                       # (2^n, n_classes)
        for j, c in enumerate(self.class_names):
            lo, hi = self.class_guardrails.get(c, (0.0, 1.0))
            cost = cost + P * np.maximum(0.0, CW[:, j] - hi) ** 2
            cost = cost + P * np.maximum(0.0, lo - CW[:, j]) ** 2

        if self.liquidity is not None and self.min_liquidity > 0:
            port_liq = W @ self.liquidity                  # (2^n,) weighted-avg liquidity
            cost = cost + P * np.maximum(0.0, self.min_liquidity - port_liq) ** 2

        cost[k == 0] = sentinel
        return cost

    def equal_weight_cost_table_ksector(self, states: np.ndarray,
                                        penalty: Optional[float] = None) -> np.ndarray:
        """
        Algorithm 1 restricted to a given set of weight-K bitstrings.

        Same cost as equal_weight_cost_table, but evaluated only on the sector
        `states` (from KSectorBackend), so it never materialises 2^n entries.
        Because every state here has exactly K bits, the cardinality penalty term
        is always zero and is omitted -- which is the whole point of the XY-mode
        table. Class guardrail penalties are kept.

        This is the drop-in for the K-sector engine and is byte-identical to the
        dense table restricted to the same states (verify_ksector test 3 confirms
        the resulting energies match to 1e-12). That equivalence still holds with
        transaction costs, diversification (cost_batch) and liquidity (below)
        active, since both tables call the same shared helpers on the same W.
        """
        P = self.penalty if penalty is None else penalty
        n, K = self.n, self.K
        m = len(states)
        # bit matrix (m, n) without ever building the dense space
        bits = ((states[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        W = bits / K                                        # every row sums to K bits
        cost = self.cost_batch(W)
        CW = W @ self.class_matrix.T                        # (m, n_classes)
        for j, c in enumerate(self.class_names):
            lo, hi = self.class_guardrails.get(c, (0.0, 1.0))
            cost = cost + P * np.maximum(0.0, CW[:, j] - hi) ** 2
            cost = cost + P * np.maximum(0.0, lo - CW[:, j]) ** 2
        if self.liquidity is not None and self.min_liquidity > 0:
            port_liq = W @ self.liquidity
            cost = cost + P * np.maximum(0.0, self.min_liquidity - port_liq) ** 2
        return cost

    def equal_weights(self, subset: Sequence[int]) -> np.ndarray:
        """1/K on the subset, 0 elsewhere. The spec's original weighting."""
        w = np.zeros(self.n)
        idx = list(subset)
        w[idx] = 1.0 / len(idx)
        return w

    # ── penalty calibration ─────────────────────────────────────────────────

    def recommended_penalty(self, feasible_costs: np.ndarray, safety: float = 2.0) -> float:
        """
        Smallest class violation is one asset over a cap: excess weight 1/K,
        penalised as P*(1/K)^2. For the fine to dominate the whole feasible cost
        spread you need P >= spread * K^2. The spec's P = 0.4 is roughly 12x too
        small on the 16-asset universe.
        """
        spread = float(np.max(feasible_costs) - np.min(feasible_costs))
        return safety * spread * self.K ** 2


# ── lambda calibration for the volatility -> variance switch ────────────────

def calibrate_variance_lambda(spec: ObjectiveSpec,
                              subsets: Sequence[Sequence[int]],
                              grid: Optional[Sequence[float]] = None,
                              top_frac: float = 0.05) -> dict:
    """
    Find lambda_tilde for the VARIANCE form that best preserves the VOLATILITY
    form's ranking, and report Kendall-tau — the verification the model spec
    mandates for this switch.

    Ranking is compared on equal-weight portfolios (cheap, and the ordering it
    induces is what the QAOA cost table encodes). `top_frac` restricts the
    reported "near the optimum" tau to the best slice, which is what actually
    matters for which subset wins.
    """
    from scipy.stats import kendalltau

    W = np.array([spec.equal_weights(s) for s in subsets])
    vol_spec = spec.with_(risk_mode=RiskMode.VOLATILITY)
    c_vol = vol_spec.cost_batch(W)
    order = np.argsort(c_vol)
    ntop = max(10, int(len(subsets) * top_frac))
    top = order[:ntop]

    if grid is None:
        typical_vol = float(np.median(np.sqrt(np.maximum(
            np.einsum("ij,jk,ik->i", W, spec.Sigma, W), 0.0))))
        base = spec.lam / (2.0 * max(typical_vol, 1e-9))
        grid = np.geomspace(base / 8.0, base * 8.0, 49)

    best = None
    for lt in grid:
        c_var = spec.with_(risk_mode=RiskMode.VARIANCE, lam=float(lt)).cost_batch(W)
        tau_all = kendalltau(c_vol, c_var).statistic
        tau_top = kendalltau(c_vol[top], c_var[top]).statistic
        same = int(np.argmin(c_vol)) == int(np.argmin(c_var))
        rec = {"lam_tilde": float(lt), "tau_all": float(tau_all),
               "tau_top": float(tau_top), "same_argmin": bool(same)}
        if best is None or (rec["tau_top"], rec["tau_all"]) > (best["tau_top"], best["tau_all"]):
            best = rec
    best["n_subsets"] = len(subsets)
    best["top_frac"] = top_frac
    return best


__all__ = ["ObjectiveSpec", "RiskMode", "calibrate_variance_lambda", "turnover"]
