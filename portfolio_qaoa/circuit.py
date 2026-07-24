"""Alg 5 -- cost_layer, Alg 6 -- xy_ring_mixer, Alg 7 -- run_circuit, Alg 8 -- energy.

Honest labelling (see spec): applying ring edges sequentially is NOT the same
unitary as exp(-i*beta*H_XY) -- adjacent edges share a qubit and do not
commute (measured difference 3.2e-2, see verify.py test 5). Both are
legitimate ansaetze and sequential is what hardware physically does. This is
a "Trotterized ring" mixer -- never call it "the XY mixer" without that
qualification. Weight conservation holds exactly either way.
"""
import numpy as np


def cost_layer(psi, t, gamma):
    """Alg 5. Diagonal phase, all terms commute, no Trotter error --
    probabilities are unchanged (verify.py test 7)."""
    return psi * np.exp(-1j * gamma * t)


def xy_ring_mixer(psi, beta, n):
    """Alg 6. First-order Trotter, sequential edges (0,1),(1,2),...,(n-1,0).

    The (q+1) % n wrap edge closes the ring -- omitting it silently turns the
    ring into a chain and still passes the <N> conservation test (verify.py
    test 2); only the topology test (test 3) catches a missing wrap edge.
    """
    psi = np.array(psi, dtype=complex, copy=True)
    c = np.cos(beta)
    sn = np.sin(beta)
    N = 1 << n
    idx = np.arange(N)
    for q in range(n):
        q2 = (q + 1) % n  # the mod is the WRAP EDGE -- do not omit it
        b1 = 1 << q
        b2 = 1 << q2
        mask = ((idx & b1) != 0) & ((idx & b2) == 0)  # visits each swap pair exactly once
        a_idx = idx[mask]
        b_idx = (a_idx & ~b1) | b2
        pa = psi[a_idx]
        pb = psi[b_idx]
        psi[a_idx] = c * pa - 1j * sn * pb
        psi[b_idx] = c * pb - 1j * sn * pa
    return psi


def run_circuit(theta, psi0, t, p):
    """Alg 7. psi = psi0; for l in 0..p-1: cost_layer then xy_ring_mixer."""
    n = len(t).bit_length() - 1
    psi = psi0.copy()
    for l in range(p):
        psi = cost_layer(psi, t, theta[2 * l])
        psi = xy_ring_mixer(psi, theta[2 * l + 1], n)
    return psi


def energy(theta, psi0, t, p):
    """Alg 8. sum_s |psi[s]|^2 * t[s]. The only thing the optimizer ever sees."""
    psi = run_circuit(theta, psi0, t, p)
    probs = np.abs(psi) ** 2
    return float(np.sum(probs * t))


# ---------------------------------------------------------------------------
# Extension beyond the numbered algorithms. Alg 7/8 hard-code the Trotterized
# XY ring mixer, matching the spec 1:1. The reference table also has rows
# using the textbook bit-flip (X) mixer as a comparison/baseline ("X + ...").
# These generic variants + x_mixer below exist only to reproduce those rows;
# they are not part of the load-bearing XY-mixer design.
# ---------------------------------------------------------------------------

def x_mixer(psi, beta, n):
    """Textbook QAOA bit-flip mixer: exp(-i*beta*sum_q X_q), one qubit at a
    time. Does NOT conserve Hamming weight.
    """
    psi = np.array(psi, dtype=complex, copy=True)
    c = np.cos(beta)
    sn = np.sin(beta)
    N = 1 << n
    idx = np.arange(N)
    for q in range(n):
        b1 = 1 << q
        mask = (idx & b1) == 0
        a_idx = idx[mask]
        b_idx = a_idx | b1
        pa = psi[a_idx]
        pb = psi[b_idx]
        psi[a_idx] = c * pa - 1j * sn * pb
        psi[b_idx] = c * pb - 1j * sn * pa
    return psi


def run_circuit_generic(theta, psi0, t, p, mixer):
    n = len(t).bit_length() - 1
    psi = psi0.copy()
    for l in range(p):
        psi = cost_layer(psi, t, theta[2 * l])
        psi = mixer(psi, theta[2 * l + 1], n)
    return psi


def energy_generic(theta, psi0, t, p, mixer):
    psi = run_circuit_generic(theta, psi0, t, p, mixer)
    probs = np.abs(psi) ** 2
    return float(np.sum(probs * t))


# ---------------------------------------------------------------------------
# Open question 2 (see README): a complete-graph XY mixer would couple every
# pair of qubits instead of just ring neighbors, mixing in O(1) hops instead
# of O(n) at O(n^2) gate cost. Untested -- left as a same-interface stub so
# it's a drop-in replacement for xy_ring_mixer (e.g. via run_circuit_generic)
# once someone wants to try it.
# ---------------------------------------------------------------------------

def complete_graph_mixer(psi, beta, n):
    """Same interface as xy_ring_mixer: apply sequential XY-swap edges over
    every pair (q1, q2), q1 < q2, instead of just ring neighbors. UNTESTED.
    """
    raise NotImplementedError(
        "open question 2: complete-graph XY mixer -- untested stub, see README"
    )
