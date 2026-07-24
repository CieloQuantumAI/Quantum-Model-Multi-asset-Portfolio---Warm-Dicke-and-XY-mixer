"""Alg 2 -- warm_greedy, Alg 3 -- warm_qp, and project_capped_simplex.

Both priors are first-class, easy-to-sweep CLI parameters (see run.py), not
settings the rest of the pipeline should hard-code an opinion about: WarmQP is
the better classical guess (more overlap with the true optimum) yet produces
worse quantum results than WarmGreedy on the reference instance -- see README.
"""
import numpy as np


def warm_greedy(mu, sigma, K, eps=0.15):
    """Alg 2. score_i = mu_i / sigma_i; top-K by score get bias (1-eps), rest eps."""
    n = len(mu)
    score = mu / sigma
    S = set(np.argsort(-score)[:K].tolist())
    c = np.array([1 - eps if i in S else eps for i in range(n)])
    return c


def project_capped_simplex(y, K):
    """Nearest point x with 0 <= x <= 1, sum(x) = K, by bisecting the shift
    tau on [-2, 2] for 60 iterations.
    """
    lo, hi = -2.0, 2.0
    for _ in range(60):
        tau = 0.5 * (lo + hi)
        if np.clip(y - tau, 0.0, 1.0).sum() > K:
            lo = tau
        else:
            hi = tau
    tau = 0.5 * (lo + hi)
    return np.clip(y - tau, 0.0, 1.0)


def warm_qp(mu, Sigma, lam, K, eps, eta=0.08, T=200):
    """Alg 3. Projected-gradient descent on -ret + lam*sqrt(var) over the
    capped simplex, followed by clipping into [eps, 1-eps].
    """
    n = len(mu)
    x = (K / n) * np.ones(n)
    for _ in range(T):
        g = -mu + lam * (Sigma @ x) / np.sqrt(x @ Sigma @ x)
        x = project_capped_simplex(x - eta * g, K)
    return np.clip(x, eps, 1 - eps)
