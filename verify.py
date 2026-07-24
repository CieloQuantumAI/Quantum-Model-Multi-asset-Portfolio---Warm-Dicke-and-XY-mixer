"""Unit-test suite for the warm-started XY-mixer QAOA pipeline. Runs in ~5s.

NumPy is used for the core; SciPy is used here (and only here / in tests) to
cross-check the mixer unitaries against exp(-i*beta*H) built from Pauli
matrices -- the production path (circuit.py, optimize.py) never imports SciPy.
"""
import sys
import time

import numpy as np
from scipy.linalg import expm

from portfolio_qaoa.cost import build_cost_table, brute_force_optimum
from portfolio_qaoa.data import generate_instance
from portfolio_qaoa.state import warm_dicke, uniform_dicke
from portfolio_qaoa.warmstart import warm_greedy
from portfolio_qaoa.circuit import cost_layer, xy_ring_mixer, x_mixer, run_circuit

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


# --- shared fixtures ---------------------------------------------------
N_ASSETS, K = 6, 3
LAM, P_PEN = 1.2, 0.4
SEED = 17

mu, Sigma, names, classes, caps, floors = generate_instance(seed=SEED)
sigma_vec = np.sqrt(np.diag(Sigma))
t_xy = build_cost_table(mu, Sigma, LAM, K, P_PEN, True, classes, caps, floors)
t_x = build_cost_table(mu, Sigma, LAM, K, P_PEN, False, classes, caps, floors)
c_bias = warm_greedy(mu, sigma_vec, K, eps=0.15)
psi0 = warm_dicke(c_bias, N_ASSETS, K)


def popcount_expectation(psi, n):
    probs = np.abs(psi) ** 2
    return sum(probs[s] * bin(s).count("1") for s in range(1 << n))


def pauli_on(op, q, n):
    """Operator acting on bit q (little-endian: bit 0 is the LSB of the
    integer index, matching "bit q of s is asset q"). The kron chain must
    be built MSB-first (mats[n-1] leftmost) so mats[0] ends up as the
    least-significant tensor factor.
    """
    mats = [np.eye(2, dtype=complex)] * n
    mats[q] = op
    out = mats[n - 1]
    for qq in range(n - 2, -1, -1):
        out = np.kron(out, mats[qq])
    return out


def unitary_matrix(mixer_fn, beta, n):
    """Materialize a mixer function as an explicit 2^n x 2^n matrix by
    applying it to each computational basis vector."""
    N = 1 << n
    U = np.zeros((N, N), dtype=complex)
    for j in range(N):
        e = np.zeros(N, dtype=complex)
        e[j] = 1.0
        U[:, j] = mixer_fn(e, beta, n)
    return U


def main():
    t_start = time.time()

    # --- test 1: ||psi|| == 1 after every layer -------------------------
    theta = np.array([0.3, 0.4, 0.5, 0.6, 0.2, 0.9])  # p=3
    psi = psi0.copy()
    norms_ok = True
    for l in range(3):
        psi = cost_layer(psi, t_xy, theta[2 * l])
        norms_ok &= abs(np.linalg.norm(psi) - 1.0) < 1e-10
        psi = xy_ring_mixer(psi, theta[2 * l + 1], N_ASSETS)
        norms_ok &= abs(np.linalg.norm(psi) - 1.0) < 1e-10
    check("1. ||psi||==1 after every layer", norms_ok)

    # --- test 2: <N> unchanged by the XY mixer to 1e-10 -----------------
    n0 = popcount_expectation(psi0, N_ASSETS)
    psi1 = xy_ring_mixer(psi0, 0.6180339887, N_ASSETS)
    n1 = popcount_expectation(psi1, N_ASSETS)
    check("2. <N> conserved by XY mixer", abs(n0 - n1) < 1e-10, f"diff={abs(n0 - n1):.2e}")

    # --- test 3: topology -- wrap edge required to reach qubit 0 --------
    # |100...0> in standard MSB-first binary notation = qubit (n-1) excited,
    # i.e. s = 1 << (n-1). A single mixer application must move some
    # amplitude to qubit 0 (the last position in the string) -- this
    # requires the (n-1, 0) wrap edge specifically, since the sequential
    # edge order processes (n-2, n-1) before (n-1, 0). Test 2 (<N>
    # conservation) still passes even if the wrap edge is silently dropped
    # (turning the ring into a chain) -- this is the test that catches it.
    psi_edge = np.zeros(1 << N_ASSETS, dtype=complex)
    psi_edge[1 << (N_ASSETS - 1)] = 1.0
    psi_after = xy_ring_mixer(psi_edge, 0.9, N_ASSETS)
    amp_qubit0 = abs(psi_after[1])
    check("3. wrap edge reaches qubit 0 in one pass", amp_qubit0 > 1e-6, f"|amp|={amp_qubit0:.4f}")

    # --- test 4: brute-force optimum by enumerating all C(n,K) subsets --
    ranked, s_star = brute_force_optimum(mu, Sigma, LAM, K, P_PEN, classes, caps, floors)
    table_argmin = int(np.argmin(t_xy))
    # t_xy's argmin is taken only over weight-K bitstrings (guaranteed
    # structurally in XY mode) -- restrict the table comparison accordingly.
    weight_k = [s for s in range(1 << N_ASSETS) if bin(s).count("1") == K]
    table_best = min(weight_k, key=lambda s: t_xy[s])
    check("4. brute force matches cost-table argmin", table_best == s_star,
          f"brute={bin(s_star)} table={bin(table_best)}")

    # --- test 5: mixer unitaries vs scipy.linalg.expm of Pauli H --------
    beta = 0.3
    n = N_ASSETS
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)

    Hx = sum(pauli_on(X, q, n) for q in range(n))
    Ux_exact = expm(-1j * beta * Hx)
    Ux_seq = unitary_matrix(x_mixer, beta, n)
    diff_x = np.max(np.abs(Ux_seq - Ux_exact))
    check("5a. X mixer matches expm(-i*beta*sum X_q)", diff_x < 1e-10, f"diff={diff_x:.2e}")

    def edge_H(q1, q2):
        return 0.5 * (pauli_on(X, q1, n) @ pauli_on(X, q2, n) + pauli_on(Y, q1, n) @ pauli_on(Y, q2, n))

    def single_edge_mixer(psi, beta, n, q, q2):
        psi = np.array(psi, dtype=complex, copy=True)
        c, sn = np.cos(beta), np.sin(beta)
        idx = np.arange(1 << n)
        b1, b2 = 1 << q, 1 << q2
        mask = ((idx & b1) != 0) & ((idx & b2) == 0)
        a_idx = idx[mask]
        b_idx = (a_idx & ~b1) | b2
        pa, pb = psi[a_idx], psi[b_idx]
        psi[a_idx] = c * pa - 1j * sn * pb
        psi[b_idx] = c * pb - 1j * sn * pa
        return psi

    He01 = edge_H(0, 1)
    Ue01_exact = expm(-1j * beta * He01)
    Ue01_seq = unitary_matrix(lambda psi, b, n_: single_edge_mixer(psi, b, n_, 0, 1), beta, n)
    diff_edge = np.max(np.abs(Ue01_seq - Ue01_exact))
    check("5b. single XY edge matches expm(-i*beta*H_edge)", diff_edge < 1e-10, f"diff={diff_edge:.2e}")

    Hring = sum(edge_H(q, (q + 1) % n) for q in range(n))
    Uring_exact = expm(-1j * beta * Hring)
    Uring_seq = unitary_matrix(xy_ring_mixer, beta, n)
    diff_ring = np.max(np.abs(Uring_seq - Uring_exact))
    # This mismatch is EXPECTED and correct: adjacent ring edges share a
    # qubit and do not commute, so the sequential Trotterized product is not
    # exp(-i*beta*H_XY_ring). The spec's reference measurement was 3.2e-2 at
    # its own beta; ours differs because it depends on beta and n -- we
    # assert only that a real, non-machine-precision mismatch exists.
    check("5c. full Trotterized ring does NOT match expm (expected)",
          1e-3 < diff_ring < 1.0, f"diff={diff_ring:.4f} (spec's reference value: 3.2e-2)")

    # --- test 6: Sigma symmetric and PSD ---------------------------------
    sym_ok = np.allclose(Sigma, Sigma.T)
    eigs = np.linalg.eigvalsh(Sigma)
    check("6. Sigma symmetric and PSD", sym_ok and eigs.min() >= -1e-10,
          f"min eig={eigs.min():.2e}")

    # --- test 7: cost-layer leaves probabilities unchanged ---------------
    probs_before = np.abs(psi0) ** 2
    psi_cl = cost_layer(psi0, t_xy, 0.77)
    probs_after = np.abs(psi_cl) ** 2
    check("7. cost_layer leaves |psi|^2 unchanged", np.allclose(probs_before, probs_after))

    # --- test 8: XY mode omits the cardinality penalty --------------------
    # Pick a k != K bitstring that violates no guardrail on its own, so the
    # only possible source of a difference between t_x and t_xy is the
    # (k-K)^2 penalty term.
    s_k2 = 0  # k=0 sentinel excluded; build a genuine k=2 test bitstring instead
    s_k2 = (1 << 2) | (1 << 4)  # Bond-G + Gold, k=2, bonds=1/2=50%>=20%, no cap issues
    delta = t_x[s_k2] - t_xy[s_k2]
    expected = P_PEN * (2 - K) ** 2
    check("8. XY mode cost table has no cardinality penalty",
          abs(delta - expected) < 1e-12, f"delta={delta:.4f} expected={expected:.4f}")

    elapsed = time.time() - t_start
    print(f"\n{len(FAILURES)} failing / {8 + 2} checks total (5 has 3 sub-checks). Elapsed: {elapsed:.2f}s")
    if FAILURES:
        print("FAILED:", FAILURES)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
