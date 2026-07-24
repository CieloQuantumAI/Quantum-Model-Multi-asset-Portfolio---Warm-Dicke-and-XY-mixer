"""CLI: reproduces the reference-results table (and its comparison sweeps).

    python -m portfolio_qaoa.run table
    python -m portfolio_qaoa.run gd-comparison
    python -m portfolio_qaoa.run sweep-prior
    python -m portfolio_qaoa.run sweep-eps

WarmGreedy vs WarmQP and eps are first-class parameters (--prior, --eps),
not hard-coded choices -- see warmstart.py and the README note on why a
better classical prior (WarmQP) produces worse quantum results here.
"""
import argparse
import time

import numpy as np

from .cost import build_cost_table, brute_force_optimum, kendall_tau_sqrt_vs_quadratic
from .data import generate_instance
from .warmstart import warm_greedy, warm_qp
from .state import warm_dicke, uniform_dicke, warm_product, uniform_state
from .circuit import run_circuit, run_circuit_generic, x_mixer, energy_generic
from .optimize import train_parameters, train_parameters_gd_multistart, nelder_mead, TrainResult
from .readout import compute_metrics

K_DEFAULT = 3
LAM_DEFAULT = 1.2
PEN_DEFAULT = 0.4
SEED_DATA_DEFAULT = 17     # instance seed -- see README for why (clean, well-separated optimum)
SEED_TRAIN_DEFAULT = 5     # spec's PRNG seed for theta0 draws
SHOTS_DEFAULT = 1000


def build_instance(seed, K, lam, pen, prior, eps):
    mu, Sigma, names, classes, caps, floors = generate_instance(seed=seed)
    n = len(mu)
    sigma_vec = np.sqrt(np.diag(Sigma))

    if prior == "greedy":
        c = warm_greedy(mu, sigma_vec, K, eps=eps)
    elif prior == "qp":
        c = warm_qp(mu, Sigma, lam, K, eps=eps)
    else:
        raise ValueError(f"unknown prior {prior!r}")

    t_xy = build_cost_table(mu, Sigma, lam, K, pen, True, classes, caps, floors)
    t_x = build_cost_table(mu, Sigma, lam, K, pen, False, classes, caps, floors)
    ranked, s_star = brute_force_optimum(mu, Sigma, lam, K, pen, classes, caps, floors)

    return dict(mu=mu, Sigma=Sigma, names=names, classes=classes, caps=caps, floors=floors,
                n=n, K=K, lam=lam, pen=pen, c=c, t_xy=t_xy, t_x=t_x, ranked=ranked, s_star=s_star)


def run_row(inst, mixer, start, p, R=None, shots=SHOTS_DEFAULT, seed_train=SEED_TRAIN_DEFAULT,
            seed_shots=1234, max_iter=600, fatol=1e-9):
    """Train + readout one (mixer, start-state, p) combination.

    mixer in {"XY", "X"}. start in {"uniform", "uniform_dicke", "warm_product", "warm_dicke"}.
    """
    n, K = inst["n"], inst["K"]
    c = inst["c"]

    if start == "uniform":
        psi0 = uniform_state(n)
    elif start == "uniform_dicke":
        psi0 = uniform_dicke(n, K)
    elif start == "warm_product":
        psi0 = warm_product(c, n)
    elif start == "warm_dicke":
        psi0 = warm_dicke(c, n, K)
    else:
        raise ValueError(f"unknown start {start!r}")

    t = inst["t_xy"] if mixer == "XY" else inst["t_x"]

    if mixer == "XY":
        train = train_parameters(psi0, t, p, R=R, seed=seed_train, max_iter=max_iter, fatol=fatol)
        psi_final = run_circuit(train.theta, psi0, t, p)
    else:
        # X-mixer path: same Alg 9/10 restart loop, wired to the generic
        # (mixer-parameterized) circuit extension instead of the hard-coded
        # XY Alg 7/8 -- see circuit.py.
        train = train_x_mixer(psi0, t, p, R=R, seed=seed_train, max_iter=max_iter, fatol=fatol)
        psi_final = run_circuit_generic(train.theta, psi0, t, p, x_mixer)

    rng = np.random.default_rng(seed_shots)
    metrics = compute_metrics(psi_final, t, n, K, inst["classes"], inst["caps"], inst["floors"],
                               inst["s_star"], M=shots, rng=rng, train_evals=train.n_evals)
    metrics["train_energy"] = train.energy
    metrics["R"] = train.R
    return metrics


def train_x_mixer(psi0, t, p, R=None, seed=SEED_TRAIN_DEFAULT, max_iter=600, fatol=1e-9):
    """Same restart rule as Alg 10 (R=8 for p<=2, R=16 for p=3), just pointed
    at the generic X-mixer circuit instead of the hard-coded XY one.
    """
    if R is None:
        R = 8 if p <= 2 else 16
    rng = np.random.default_rng(seed)

    def f(theta):
        return energy_generic(theta, psi0, t, p, x_mixer)

    best = None
    total_evals = 0
    for _ in range(R):
        theta0 = rng.uniform(0.0, 2.0, size=2 * p)
        res = nelder_mead(f, theta0, max_iter=max_iter, fatol=fatol)
        total_evals += res.n_evals
        if best is None or res.value < best.value:
            best = res

    return TrainResult(theta=best.theta, energy=best.value, n_evals=total_evals, R=R)


REFERENCE_ROWS = [
    # (label, mixer, start, depths)
    ("X + uniform (textbook)", "X", "uniform", [2]),
    ("X + warm product", "X", "warm_product", [2]),
    ("X + Dicke", "X", "uniform_dicke", [1, 2, 3]),
    ("X + warm Dicke", "X", "warm_dicke", [1, 2, 3]),
    ("XY + uniform (broken)", "XY", "uniform", [2]),
    ("XY + warm product (broken)", "XY", "warm_product", [3]),
    ("XY + Dicke", "XY", "uniform_dicke", [3]),
    ("XY + warm Dicke (OUR MODEL)", "XY", "warm_dicke", [2]),
    ("XY + warm Dicke", "XY", "warm_dicke", [1]),
    ("XY + warm Dicke", "XY", "warm_dicke", [3]),
]


def cmd_table(args):
    inst = build_instance(args.seed, args.K, args.lam, args.pen, args.prior, args.eps)
    print(f"Instance: seed={args.seed}, n={inst['n']}, K={inst['K']}, "
          f"lambda={inst['lam']}, P={inst['pen']}, prior={args.prior}, eps={args.eps}")
    best_combo = inst["ranked"][0]
    runner_up = inst["ranked"][1]
    print(f"Optimum: {[inst['names'][i] for i in best_combo[1]]} cost={best_combo[0]:.4f}")
    print(f"Runner-up: {[inst['names'][i] for i in runner_up[1]]} cost={runner_up[0]:.4f} "
          f"(gap={runner_up[0] - best_combo[0]:.4f})\n")

    header = f"{'combination':<32} {'p':>2} {'P(opt)':>8} {'P(feas)':>8} {'P(exactlyK)':>12} {'shots@99':>9}"
    print(header)
    print("-" * len(header))
    rows_out = []
    for label, mixer, start, depths in REFERENCE_ROWS:
        for p in depths:
            t0 = time.time()
            # Reference-table settings are explicit: R=16 for every row
            # (overriding Alg 10's own p<=2 -> R=8 default rule, which still
            # applies wherever R isn't pinned -- see run_row's default).
            m = run_row(inst, mixer, start, p, R=16, shots=args.shots)
            elapsed = time.time() - t0
            shots99 = m["shots_99"]
            shots99_s = "inf" if shots99 == float("inf") else str(shots99)
            print(f"{label:<32} {p:>2} {m['p_optimum']*100:>7.1f}% {m['p_feasible']*100:>7.1f}% "
                  f"{m['p_exactly_K']*100:>11.1f}% {shots99_s:>9}  ({elapsed:.1f}s)")
            rows_out.append((label, p, m))
    return inst, rows_out


def cmd_gd_comparison(args):
    inst = build_instance(args.seed, args.K, args.lam, args.pen, args.prior, args.eps)
    psi0 = warm_dicke(inst["c"], inst["n"], inst["K"])
    t = inst["t_xy"]
    p = args.p

    print("Negative control: gradient descent (finite-difference), multi-start, "
          "vs Nelder-Mead multi-start -- see design decision 2.\n")
    print(f"{'method':<28} {'lr':>6} {'n_iter':>7} {'R':>3} {'energy':>10} {'grad_norm':>10}")
    for lr in (0.15, 0.05, 0.01):
        for n_iter in (120, 1000):
            best, _all = train_parameters_gd_multistart(psi0, t, p, lr=lr, n_iter=n_iter, R=8,
                                                          seed=args.seed_train)
            print(f"{'GD multistart R=8':<28} {lr:>6} {n_iter:>7} {8:>3} {best.energy:>10.4f} "
                  f"{best.grad_norm:>10.2e}")

    nm = train_parameters(psi0, t, p, R=16, seed=args.seed_train)
    print(f"{'Nelder-Mead multistart':<28} {'-':>6} {600:>7} {16:>3} {nm.energy:>10.4f} {'-':>10}")


def cmd_sweep_prior(args):
    """Open question 1 hook: sweep prior x eps. Runs on the current n=6
    instance; scaling to an 18-asset set needs a bigger generator (not
    built here) but this command is already parameterized for it.
    """
    print(f"{'prior':<8} {'eps':>5} {'p':>2} {'P(opt)':>8} {'P(feas)':>8}")
    for prior in ("greedy", "qp"):
        for eps in args.eps_values:
            inst = build_instance(args.seed, args.K, args.lam, args.pen, prior, eps)
            m = run_row(inst, "XY", "warm_dicke", args.p, shots=args.shots)
            print(f"{prior:<8} {eps:>5.2f} {args.p:>2} {m['p_optimum']*100:>7.1f}% {m['p_feasible']*100:>7.1f}%")


def cmd_sweep_eps(args):
    print(f"{'eps':>5} {'p':>2} {'P(opt)':>8} {'P(feas)':>8}")
    for eps in args.eps_values:
        inst = build_instance(args.seed, args.K, args.lam, args.pen, args.prior, eps)
        m = run_row(inst, "XY", "warm_dicke", args.p, shots=args.shots)
        print(f"{eps:>5.2f} {args.p:>2} {m['p_optimum']*100:>7.1f}% {m['p_feasible']*100:>7.1f}%")


def cmd_kendall(args):
    inst = build_instance(args.seed, args.K, args.lam, args.pen, args.prior, args.eps)
    tau = kendall_tau_sqrt_vs_quadratic(inst["mu"], inst["Sigma"], inst["lam"], args.lam_tilde,
                                         inst["K"], inst["classes"], inst["caps"], inst["floors"],
                                         top_m=args.top_m)
    print(f"Kendall-tau(sqrt(var) ranking, lam_tilde*var ranking, top_m={args.top_m}) = {tau:.4f}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=SEED_DATA_DEFAULT, help="synthetic-instance seed")
    p.add_argument("--seed-train", type=int, default=SEED_TRAIN_DEFAULT, help="Nelder-Mead PRNG seed")
    p.add_argument("--K", type=int, default=K_DEFAULT)
    p.add_argument("--lam", type=float, default=LAM_DEFAULT)
    p.add_argument("--pen", type=float, default=PEN_DEFAULT, help="guardrail penalty coefficient P")
    p.add_argument("--prior", choices=["greedy", "qp"], default="greedy")
    p.add_argument("--eps", type=float, default=0.15)
    p.add_argument("--shots", type=int, default=SHOTS_DEFAULT)

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("table", help="reproduce the full reference table").set_defaults(func=cmd_table)

    gd = sub.add_parser("gd-comparison", help="GD negative control vs Nelder-Mead")
    gd.add_argument("--p", type=int, default=2)
    gd.set_defaults(func=cmd_gd_comparison)

    sp = sub.add_parser("sweep-prior", help="sweep prior x eps (open question 1 hook)")
    sp.add_argument("--p", type=int, default=2)
    sp.add_argument("--eps-values", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.45])
    sp.set_defaults(func=cmd_sweep_prior)

    se = sub.add_parser("sweep-eps", help="sweep eps at fixed prior")
    se.add_argument("--p", type=int, default=2)
    se.add_argument("--eps-values", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.45])
    se.set_defaults(func=cmd_sweep_eps)

    kt = sub.add_parser("kendall", help="Kendall-tau: sqrt(var) ranking vs lam_tilde*var ranking")
    kt.add_argument("--lam-tilde", type=float, default=3.0)
    kt.add_argument("--top-m", type=int, default=None)
    kt.set_defaults(func=cmd_kendall)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
