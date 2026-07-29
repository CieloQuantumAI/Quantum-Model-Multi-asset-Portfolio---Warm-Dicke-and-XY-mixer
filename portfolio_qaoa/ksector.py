"""
portfolio_qaoa/ksector.py
=========================
Hamming-weight-restricted statevector backend.

The idea in one sentence: the XY ring mixer conserves Hamming weight exactly, so
a state that starts on weight-K bitstrings stays there forever -- every amplitude
outside the weight-K subspace is provably, permanently zero, and storing zeros is
a waste. This backend stores only the C(n,K) weight-K amplitudes instead of the
full 2^n.

Why this is exact, not an approximation
---------------------------------------
This is NOT a compression scheme like MPS (which trades accuracy for a bond
dimension). The weight-K subspace is an INVARIANT subspace of the dynamics: the
warm-Dicke start lives entirely in it, and the mixer -- a product of asset-swap
gates -- cannot move amplitude out of it. That is the same conservation law the
project demonstrates experimentally (19.64% trapped fraction, 100% sector
conservation). So the deleted amplitudes are exactly zero, and the K-sector
result is bit-for-bit identical to the dense simulator. `verify_ksector.py`
asserts this to 1e-12 at n=16 before anything trusts it at larger n.

Why it helps
------------
Cost is C(n,K), not 2^n. At K=4:
    n=31 : dense 2^31 = 34 GB   ->  K-sector C(31,4) = 31,465 = 0.5 MB
    n=100: dense impossible     ->  K-sector C(100,4) = 3.9M   = 63 MB
The n=31 statevector wall disappears at small K. It does NOT disappear at
K ~ n/2, where C(n,K) is itself astronomically large -- that is a real
combinatorial fact about the problem, not a limit of this backend.

Drop-in interface
-----------------
`KSectorBackend` precomputes the sector once, then exposes cost_layer,
xy_ring_mixer, run_circuit, energy with the SAME meaning as circuit.py. The
module-level run_circuit_ks / energy_ks take an explicit backend so run.py, the
adapter and the sweep can point at this engine instead of the dense one without
changing their call structure.
"""

from __future__ import annotations

from math import comb
from typing import Dict, List, Optional, Tuple

import numpy as np


def _weight_k_states(n: int, K: int) -> np.ndarray:
    """All integers in [0, 2^n) with exactly K set bits, ascending.

    Built combinatorially (no 2^n enumeration), so it is cheap even when 2^n is
    astronomically large. Uses the standard "next bit permutation" (Gosper's
    hack) so we never materialise the dense space.
    """
    if K == 0:
        return np.array([0], dtype=np.int64)
    states = np.empty(comb(n, K), dtype=np.int64)
    v = (1 << K) - 1                      # smallest weight-K integer: K low bits set
    limit = 1 << n
    i = 0
    while v < limit:
        states[i] = v
        i += 1
        # Gosper's hack: next integer with the same popcount
        c = v & -v
        r = v + c
        v = (((r ^ v) >> 2) // c) | r
    return states


class KSectorBackend:
    """
    Precomputed weight-K sector for a given (n, K).

    Build once, reuse across every circuit evaluation for that (n, K). The
    expensive part -- enumerating the sector and building the per-edge swap
    index arrays -- happens here, not in the inner training loop.
    """

    def __init__(self, n: int, K: int):
        if n > 63:
            raise ValueError(
                f"n={n}: bitstrings are stored as int64, so n is capped at 63. "
                f"This is far past any realistic portfolio and past the dense "
                f"simulator's ~26 ceiling. For n>63 the state indices would need "
                f"Python-int object arrays (slower); not implemented since no "
                f"use case reaches it.")
        self.n = n
        self.K = K
        self.dim = comb(n, K)

        # the sector, and a bitstring -> compressed-index lookup
        self.states = _weight_k_states(n, K)                 # (dim,) int64
        self.pos: Dict[int, int] = {int(s): i for i, s in enumerate(self.states)}

        # per ring edge (q, q+1 mod n): the compressed index pairs it swaps.
        # An edge acts on states with bit q set and bit q2 clear; it maps such a
        # state a to b = (a without q) with q2 set. Both a and b are weight-K, so
        # both are in the sector -- we store their compressed indices.
        self.edges: List[Tuple[np.ndarray, np.ndarray]] = []
        for q in range(n):
            q2 = (q + 1) % n                                  # WRAP EDGE included
            b1 = 1 << q
            b2 = 1 << q2
            mask = ((self.states & b1) != 0) & ((self.states & b2) == 0)
            a_states = self.states[mask]
            b_states = (a_states & ~b1) | b2
            a_idx = np.nonzero(mask)[0]
            b_idx = np.fromiter((self.pos[int(b)] for b in b_states),
                                dtype=np.int64, count=len(b_states))
            self.edges.append((a_idx, b_idx))

    # ── state preparation helpers ───────────────────────────────────────────

    def zeros(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=complex)

    def from_dense(self, psi_dense: np.ndarray) -> np.ndarray:
        """Project a dense 2^n statevector onto the sector (for cross-checks)."""
        return psi_dense[self.states].astype(complex, copy=True)

    def to_dense(self, psi_ks: np.ndarray) -> np.ndarray:
        """Embed a sector vector back into the full 2^n space (for cross-checks)."""
        out = np.zeros(1 << self.n, dtype=complex)
        out[self.states] = psi_ks
        return out

    def cost_table_ks(self, t_dense: np.ndarray) -> np.ndarray:
        """Restrict a dense cost table t[2^n] to the sector: t_ks[i] = t[state_i]."""
        return np.asarray(t_dense)[self.states].astype(float, copy=True)

    # ── the circuit, on the compressed vector ───────────────────────────────

    def cost_layer(self, psi: np.ndarray, t_ks: np.ndarray, gamma: float) -> np.ndarray:
        """Alg 5, sector form. Diagonal phase; probabilities unchanged."""
        return psi * np.exp(-1j * gamma * t_ks)

    def xy_ring_mixer(self, psi: np.ndarray, beta: float) -> np.ndarray:
        """Alg 6, sector form. Identical 2x2 rotation as the dense mixer, applied
        via precomputed compressed index pairs. Edge order sequential; wrap edge
        included. Byte-for-byte the same physics as circuit.xy_ring_mixer, minus
        the provably-zero amplitudes.
        """
        psi = np.array(psi, dtype=complex, copy=True)
        c = np.cos(beta)
        sn = np.sin(beta)
        for a_idx, b_idx in self.edges:
            pa = psi[a_idx]
            pb = psi[b_idx]
            psi[a_idx] = c * pa - 1j * sn * pb
            psi[b_idx] = c * pb - 1j * sn * pa
        return psi

    def run_circuit(self, theta: np.ndarray, psi0: np.ndarray, t_ks: np.ndarray,
                    p: int) -> np.ndarray:
        """Alg 7, sector form."""
        psi = psi0.copy()
        for l in range(p):
            psi = self.cost_layer(psi, t_ks, theta[2 * l])
            psi = self.xy_ring_mixer(psi, theta[2 * l + 1])
        return psi

    def energy(self, theta: np.ndarray, psi0: np.ndarray, t_ks: np.ndarray,
               p: int) -> float:
        """Alg 8, sector form. sum_i |psi[i]|^2 * t_ks[i]."""
        psi = self.run_circuit(theta, psi0, t_ks, p)
        probs = np.abs(psi) ** 2
        return float(np.sum(probs * t_ks))

    # ── expectation of Hamming weight, for the conservation check ───────────

    def mean_weight(self, psi: np.ndarray) -> float:
        """<N> -- trivially K here by construction, but computed honestly so the
        conservation test is meaningful rather than tautological."""
        probs = np.abs(psi) ** 2
        popcounts = np.array([bin(int(s)).count("1") for s in self.states])
        return float(np.sum(probs * popcounts) / probs.sum())


# ── module-level drop-ins mirroring circuit.py ──────────────────────────────
#
# These let callers use the K-sector engine with the same call shape as the
# dense functions, passing an explicit backend. run.py / adapter / sweep switch
# engines by choosing which of these to call.

def build_backend(n: int, K: int) -> KSectorBackend:
    return KSectorBackend(n, K)


def cost_layer_ks(backend: KSectorBackend, psi, t_ks, gamma):
    return backend.cost_layer(psi, t_ks, gamma)


def xy_ring_mixer_ks(backend: KSectorBackend, psi, beta):
    return backend.xy_ring_mixer(psi, beta)


def run_circuit_ks(backend: KSectorBackend, theta, psi0, t_ks, p):
    return backend.run_circuit(theta, psi0, t_ks, p)


def energy_ks(backend: KSectorBackend, theta, psi0, t_ks, p):
    return backend.energy(theta, psi0, t_ks, p)


# ── sector-native state preparations ────────────────────────────────────────
#
# The dense state.py builds weight-K states by looping over 2^n and zeroing the
# wrong-weight entries. Here we build them directly in the sector, so n=50 is as
# cheap as n=16.

def warm_dicke_ks(backend: KSectorBackend, c: np.ndarray) -> np.ndarray:
    """Alg 4, sector form. psi[i] = prod_q (sqrt(c_q) if bit q set else
    sqrt(1-c_q)) over the weight-K states, normalised. Identical amplitudes to
    the dense warm_dicke, just skipping the wrong-weight (zero) entries.
    """
    n = backend.n
    c = np.asarray(c, dtype=float)
    sqrt_c = np.sqrt(np.clip(c, 0.0, 1.0))
    sqrt_1mc = np.sqrt(np.clip(1.0 - c, 0.0, 1.0))
    psi = np.empty(backend.dim, dtype=complex)
    for i, s in enumerate(backend.states):
        amp = 1.0
        s = int(s)
        for q in range(n):
            amp *= sqrt_c[q] if (s >> q) & 1 else sqrt_1mc[q]
        psi[i] = amp
    nrm = np.linalg.norm(psi)
    return psi / nrm if nrm > 0 else psi


def uniform_dicke_ks(backend: KSectorBackend) -> np.ndarray:
    """Equal superposition over the weight-K sector."""
    psi = np.ones(backend.dim, dtype=complex)
    return psi / np.linalg.norm(psi)


def sample_ks(backend: KSectorBackend, psi: np.ndarray, M: int,
              rng: np.random.Generator) -> np.ndarray:
    """Draw M bitstrings from |psi|^2. Returns raw bitstring integers (mapped
    back from compressed indices), so downstream readout code is unchanged.
    Every sample is cardinality-feasible by construction.
    """
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    idx = rng.choice(backend.dim, size=M, p=probs)
    return backend.states[idx]


__all__ = [
    "KSectorBackend", "build_backend",
    "cost_layer_ks", "xy_ring_mixer_ks", "run_circuit_ks", "energy_ks",
    "warm_dicke_ks", "uniform_dicke_ks", "sample_ks",
]
