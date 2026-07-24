"""Alg 4 -- warm_dicke, plus uniform_dicke / warm_product / uniform_state used
to reproduce the comparison rows in the reference table.

The weight-K projection in warm_dicke is mandatory, not stylistic: a raw warm
product state prod_i Ry(theta_i)|0> spreads amplitude over every portfolio
size, and since the XY mixer conserves size, any weight outside the K-sector
is trapped forever at any depth (see xy_ring_mixer in circuit.py and the
"XY + warm product (broken)" / "XY + uniform (broken)" rows).
"""
import numpy as np


def warm_dicke(c, n, K):
    """Alg 4. Biased Dicke state: amplitude on every s with popcount(s) == K
    only, weighted by the per-asset bias c, then normalized.
    """
    N = 1 << n
    psi = np.zeros(N, dtype=complex)
    for s in range(N):
        if bin(s).count("1") != K:
            continue
        a = 1.0
        for q in range(n):
            bit = (s >> q) & 1
            a *= np.sqrt(c[q]) if bit else np.sqrt(1 - c[q])
        psi[s] = a
    return psi / np.linalg.norm(psi)


def uniform_dicke(n, K):
    """Unweighted Dicke state: equal amplitude on every weight-K bitstring.
    Equivalent to warm_dicke with a flat bias c_i = 0.5 for all i.
    """
    return warm_dicke(np.full(n, 0.5), n, K)


def warm_product(c, n):
    """Unprojected warm product state prod_i (sqrt(1-c_i)|0> + sqrt(c_i)|1>),
    spread over every Hamming weight. Used only to reproduce the "broken"
    comparison rows -- combined with the XY mixer, everything outside the
    K-sector is permanently trapped.
    """
    N = 1 << n
    psi = np.zeros(N, dtype=complex)
    for s in range(N):
        a = 1.0
        for q in range(n):
            bit = (s >> q) & 1
            a *= np.sqrt(c[q]) if bit else np.sqrt(1 - c[q])
        psi[s] = a
    return psi / np.linalg.norm(psi)


def uniform_state(n):
    """Equal superposition over all 2^n bitstrings -- the textbook QAOA start
    used by the "X + uniform" comparison row (not a Dicke state).
    """
    N = 1 << n
    return np.full(N, 1.0 / np.sqrt(N), dtype=complex)
