"""Alg 1 -- build_cost_table, now delegating to the shared objective so the
quantum phase table and the classical benchmark are the SAME function.

Why this changed
----------------
The original build_cost_table defined the cost inline. So did the classical
benchmark. Two definitions of one objective drift apart -- the same failure mode
as selecting on Sharpe while benchmarking on cost. The fix is structural: there
is now exactly one objective, ObjectiveSpec.equal_weight_cost_table, and this
module calls it.

build_cost_table keeps its original signature so nothing downstream breaks, but
it is a thin wrapper over the shared objective. Verified identical to the old
inline version to 1e-17 on the weight-K sector.

The brute-force optimum and the Kendall-tau helper are unchanged -- they are
independent cross-checks and deliberately share no code path with the table.
"""
import itertools

import numpy as np

from portfolio.objective import ObjectiveSpec, RiskMode


def bits(s, n):
    """Bit q of s is asset q. Returns a float array of length n."""
    return np.array([(s >> q) & 1 for q in range(n)], dtype=float)


def _spec_from_args(mu, Sigma, lam, K, classes, caps, floors, P, risk_mode):
    """Rebuild an ObjectiveSpec from the loose Alg-1 arguments so
    build_cost_table can keep its original signature while routing through the
    shared objective. Prefer build_cost_table_from_spec when you already hold a
    spec.
    """
    n = len(mu)
    guardrails = {name: (floors.get(name, 0.0), caps.get(name, 1.0)) for name in classes}
    return ObjectiveSpec(
        mu=np.asarray(mu, float), Sigma=np.asarray(Sigma, float), lam=lam, K=K,
        class_groups={name: list(idx) for name, idx in classes.items()},
        class_guardrails=guardrails,
        weight_bounds_lo=np.zeros(n), weight_bounds_hi=np.ones(n),
        tickers=[f"a{i}" for i in range(n)], risk_mode=risk_mode, penalty=P,
    )


def build_cost_table(mu, Sigma, lam, K, P, xy_mode, classes, caps, floors,
                     risk_mode=RiskMode.VOLATILITY):
    """Alg 1, via the shared objective. Signature unchanged from the original.

    Cardinality penalty is added only when xy_mode is False (the XY mixer
    enforces cardinality structurally).
    """
    spec = _spec_from_args(mu, Sigma, lam, K, classes, caps, floors, P, risk_mode)
    return spec.equal_weight_cost_table(xy_mode=xy_mode, penalty=P)


def build_cost_table_from_spec(spec, xy_mode, P):
    """Preferred entry point when you already hold an ObjectiveSpec (e.g. from
    the adapter). Identical result to build_cost_table.
    """
    return spec.equal_weight_cost_table(xy_mode=xy_mode, penalty=P)


def portfolio_cost(combo, mu, Sigma, lam, K, P, classes, caps, floors):
    """Cost of one specific K-subset, computed independently of the bitstring
    cost table (no shared code path) -- used by brute_force_optimum as a
    cross-check, and by the Kendall-tau helper.
    """
    n = len(mu)
    b = np.zeros(n)
    b[list(combo)] = 1.0
    k = len(combo)
    w = b / k
    ret = mu @ w
    var = w @ Sigma @ w
    c = -ret + lam * np.sqrt(var)
    for g, idx in classes.items():
        w_g = w[idx].sum()
        cap_g = caps.get(g, 1.0)
        floor_g = floors.get(g, 0.0)
        c += P * max(0.0, w_g - cap_g) ** 2
        c += P * max(0.0, floor_g - w_g) ** 2
    return c


def brute_force_optimum(mu, Sigma, lam, K, P, classes, caps, floors):
    """Enumerate all C(n,K) subsets directly (independent of build_cost_table)
    and return the ranked list [(cost, combo), ...] ascending, plus the
    bitstring index of the optimum.
    """
    n = len(mu)
    ranked = []
    for combo in itertools.combinations(range(n), K):
        c = portfolio_cost(combo, mu, Sigma, lam, K, P, classes, caps, floors)
        ranked.append((c, combo))
    ranked.sort(key=lambda x: x[0])
    best_combo = ranked[0][1]
    s_star = 0
    for i in best_combo:
        s_star |= 1 << i
    return ranked, s_star


def kendall_tau_sqrt_vs_quadratic(mu, Sigma, lam, lam_tilde, K, classes, caps, floors, top_m=None):
    """Kendall-tau rank agreement between the sqrt(var) and lam_tilde*var
    rankings, restricted to the top_m portfolios by the sqrt ranking. Supports
    the spec's volatility -> variance switch (TODO(hardware)).
    """
    n = len(mu)
    combos = list(itertools.combinations(range(n), K))
    sqrt_cost = {c: portfolio_cost(c, mu, Sigma, lam, K, 0.0, {}, {}, {}) for c in combos}
    quad_cost = {}
    for c in combos:
        b = np.zeros(n)
        b[list(c)] = 1.0
        w = b / K
        ret = mu @ w
        var = w @ Sigma @ w
        quad_cost[c] = -ret + lam_tilde * var

    order = sorted(combos, key=lambda c: sqrt_cost[c])
    if top_m is not None:
        order = order[:top_m]

    ranks_sqrt = {c: i for i, c in enumerate(order)}
    ranks_quad = {c: i for i, c in enumerate(sorted(order, key=lambda c: quad_cost[c]))}

    m = len(order)
    concordant = discordant = 0
    for a, b_ in itertools.combinations(order, 2):
        d_sqrt = ranks_sqrt[a] - ranks_sqrt[b_]
        d_quad = ranks_quad[a] - ranks_quad[b_]
        if d_sqrt * d_quad > 0:
            concordant += 1
        elif d_sqrt * d_quad < 0:
            discordant += 1
    total_pairs = m * (m - 1) / 2
    if total_pairs == 0:
        return 1.0
    return (concordant - discordant) / total_pairs
