"""Alg 9 -- nelder_mead, Alg 10 -- train_parameters, plus a gradient-descent
negative control (comparison table only -- see design decision 2).

Selection rule (enforced structurally, not just by convention): everything in
this module selects on `energy` alone. Nothing here ever sees which
bitstring is the true optimum or a P(optimum)-style metric -- that quantity
only exists in readout.py, the reporting layer. On a real problem the
optimum is unknown, so training could never use it; keeping optimize.py
blind to it by construction makes that impossible to violate by accident.
"""
from dataclasses import dataclass, field

import numpy as np

from .circuit import energy


@dataclass
class NMResult:
    theta: np.ndarray
    value: float
    n_evals: int
    n_iter: int


def nelder_mead(f, theta0, max_iter=600, fatol=1e-9):
    """Alg 9. Nelder-Mead from scratch: reflect/expand/contract/shrink."""
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5
    theta0 = np.asarray(theta0, dtype=float)
    d = theta0.shape[0]

    verts = np.empty((d + 1, d))
    verts[0] = theta0
    for i in range(d):
        v = theta0.copy()
        v[i] += 0.25
        verts[i + 1] = v
    vals = np.array([f(v) for v in verts])
    n_evals = d + 1

    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        order = np.argsort(vals)
        verts = verts[order]
        vals = vals[order]

        if abs(vals[d] - vals[0]) < fatol:
            n_iter -= 1
            break

        xbar = verts[:d].mean(axis=0)
        worst = verts[d]

        xr = xbar + alpha * (xbar - worst)
        fr = f(xr)
        n_evals += 1

        if fr < vals[0]:
            xe = xbar + gamma * (xr - xbar)
            fe = f(xe)
            n_evals += 1
            if fe < fr:
                verts[d], vals[d] = xe, fe
            else:
                verts[d], vals[d] = xr, fr
        elif fr < vals[d - 1]:
            verts[d], vals[d] = xr, fr
        else:
            xc = xbar + rho * (worst - xbar)
            fc = f(xc)
            n_evals += 1
            if fc < vals[d]:
                verts[d], vals[d] = xc, fc
            else:
                for i in range(1, d + 1):
                    verts[i] = verts[0] + sigma * (verts[i] - verts[0])
                    vals[i] = f(verts[i])
                    n_evals += 1

    order = np.argsort(vals)
    return NMResult(theta=verts[order[0]], value=float(vals[order[0]]), n_evals=n_evals, n_iter=n_iter)


@dataclass
class TrainResult:
    theta: np.ndarray
    energy: float
    n_evals: int  # total circuit evaluations across all restarts
    R: int
    per_restart: list = field(default_factory=list)


def train_parameters(psi0, t, p, R=None, seed=5, max_iter=600, fatol=1e-9):
    """Alg 10. R restarts of Nelder-Mead from Uniform(0,2)^(2p) starts, keep
    the lowest-energy run. R=8 for p<=2, R=16 for p=3 unless overridden.
    """
    if R is None:
        R = 8 if p <= 2 else 16
    rng = np.random.default_rng(seed)

    def f(theta):
        return energy(theta, psi0, t, p)

    best = None
    per_restart = []
    total_evals = 0
    for _ in range(R):
        theta0 = rng.uniform(0.0, 2.0, size=2 * p)
        res = nelder_mead(f, theta0, max_iter=max_iter, fatol=fatol)
        total_evals += res.n_evals
        per_restart.append(res)
        if best is None or res.value < best.value:
            best = res

    return TrainResult(theta=best.theta, energy=best.value, n_evals=total_evals, R=R, per_restart=per_restart)


# ---------------------------------------------------------------------------
# Negative control, for the comparison table ONLY -- never the production
# optimizer (design decision 2). Gradient descent via finite differences.
# Parameter-shift gradients on hardware are still gradient descent and will
# hit the same minimum; use COBYLA or SPSA on hardware, not gradients.
# ---------------------------------------------------------------------------

@dataclass
class GDResult:
    theta: np.ndarray
    energy: float
    grad_norm: float
    n_evals: int


def train_parameters_gd(psi0, t, p, lr=0.05, n_iter=1000, seed=5, fd_eps=1e-4):
    rng = np.random.default_rng(seed)
    d = 2 * p
    theta = rng.uniform(0.0, 2.0, size=d)

    def f(th):
        return energy(th, psi0, t, p)

    n_evals = 0
    grad_norm = 0.0
    for _ in range(n_iter):
        f0 = f(theta)
        n_evals += 1
        grad = np.empty(d)
        for i in range(d):
            th2 = theta.copy()
            th2[i] += fd_eps
            grad[i] = (f(th2) - f0) / fd_eps
            n_evals += 1
        grad_norm = float(np.linalg.norm(grad))
        theta = theta - lr * grad

    final_energy = f(theta)
    n_evals += 1
    return GDResult(theta=theta, energy=final_energy, grad_norm=grad_norm, n_evals=n_evals)


def train_parameters_gd_multistart(psi0, t, p, lr=0.05, n_iter=1000, R=8, seed=5, fd_eps=1e-4):
    """Multi-start GD -- included to show restarts don't rescue it (unlike NM)."""
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(R):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        results.append(train_parameters_gd(psi0, t, p, lr=lr, n_iter=n_iter, seed=sub_seed, fd_eps=fd_eps))
    best = min(results, key=lambda r: r.energy)
    return best, results


# ---------------------------------------------------------------------------
# Open question 4 (see README): INTERP parameter transfer -- tune theta at a
# small n, transfer to a larger n by interpolating the (gamma, beta)
# schedule to more layers, then locally refine. UNTESTED beyond this file:
# the spec's target scale (n=10-14 -> n=25-30) is far past the n=6 instance
# used here, so this only documents the intended interface.
# ---------------------------------------------------------------------------

def interp_transfer_theta(theta, p_target):
    """Linearly interpolate a trained (gamma_1, beta_1, ..., gamma_p, beta_p)
    schedule (length 2*p) up to p_target layers (length 2*p_target), the
    standard INTERP heuristic (Zhou et al.) for warm-starting a deeper
    circuit from a shallower one. Returns a new theta0 for further local
    optimization (e.g. via nelder_mead) -- does not train anything itself.
    """
    theta = np.asarray(theta, dtype=float)
    p_source = theta.shape[0] // 2
    if p_target == p_source:
        return theta.copy()
    gammas = theta[0::2]
    betas = theta[1::2]
    src_x = np.linspace(0.0, 1.0, p_source)
    tgt_x = np.linspace(0.0, 1.0, p_target)
    gammas_t = np.interp(tgt_x, src_x, gammas)
    betas_t = np.interp(tgt_x, src_x, betas)
    theta_t = np.empty(2 * p_target)
    theta_t[0::2] = gammas_t
    theta_t[1::2] = betas_t
    return theta_t
