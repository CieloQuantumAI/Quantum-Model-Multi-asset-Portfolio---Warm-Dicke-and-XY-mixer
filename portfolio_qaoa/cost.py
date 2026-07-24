"""Alg 1 -- build_cost_table, plus an independent brute-force optimum finder
and an optional sqrt-vs-quadratic ranking-agreement helper.
"""
import itertools

import numpy as np


def bits(s, n):
    """Bit q of s is asset q. Returns a float array of length n."""
    return np.array([(s >> q) & 1 for q in range(n)], dtype=float)


def build_cost_table(mu, Sigma, lam, K, P, xy_mode, classes, caps, floors):
    """Alg 1. t[s] for every bitstring s in 0 .. 2^n - 1.

    Cardinality is enforced structurally by the XY mixer (design decision 1),
    so the (k-K)^2 penalty is only added when xy_mode is False.
    """
    n = len(mu)
    N = 1 << n
    t = np.zeros(N)
    for s in range(N):
        b = bits(s, n)
        k = int(b.sum())
        if k == 0:
            t[s] = 3.0  # sentinel: empty portfolio, never chosen
            continue
        w = b / k
        ret = mu @ w
        var = w @ Sigma @ w
        # TODO(hardware): sqrt(var) (volatility) is a known defect for hardware
        # compilation -- it isn't quadratic in x, so it can't be built from
        # Z_i / Z_i Z_j rotations the way `var` itself could. Fine on a
        # statevector simulator (any diagonal is realizable), but the intended
        # fix for real hardware is c = -ret + lam_tilde * var, with lam_tilde
        # re-tuned so the ranking of top portfolios is preserved (check via
        # kendall_tau_sqrt_vs_quadratic below). Left as sqrt(var) here per spec.
        c = -ret + lam * np.sqrt(var)
        if not xy_mode:
            c += P * (k - K) ** 2
        for g, idx in classes.items():
            w_g = w[idx].sum()
            cap_g = caps.get(g, 1.0)
            floor_g = floors.get(g, 0.0)
            c += P * max(0.0, w_g - cap_g) ** 2
            c += P * max(0.0, floor_g - w_g) ** 2
        t[s] = c
    return t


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
    """Optional helper for the TODO(hardware) note: Kendall-tau rank
    agreement between ranking by -ret + lam*sqrt(var) (current, simulator-only)
    and -ret + lam_tilde*var (hardware-compatible quadratic form), restricted
    to the top_m portfolios by the sqrt ranking (default: all of them).

    Implemented with plain pairwise counting (no SciPy dependency) since this
    helper lives in the core, not in verify.py.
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
