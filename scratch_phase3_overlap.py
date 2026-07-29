"""Phase 3 supplement -- top-K overlap of each prior with the true equal-weight
optimum, for every (prior, eps) cell the sweep-prior command covers. No
training needed, so this is fast; sweep-prior itself supplies P(optimum).
"""
import numpy as np

from portfolio_qaoa.adapter import build_qaoa_instance
from portfolio_qaoa.warmstart import warm_greedy, warm_qp

inst = build_qaoa_instance(16, verbose=True)
n, K = inst.n, inst.K
true_opt = set(inst.ranked[0][1])
true_opt_tickers = sorted(inst.names[i] for i in true_opt)
print(f"\ntrue equal-weight optimum subset: {true_opt_tickers}\n")

print(f"{'prior':<8} {'eps':>5}  top-K picks{'':<45} overlap")
for prior in ("greedy", "qp"):
    for eps in (0.05, 0.15, 0.30, 0.45):
        if prior == "greedy":
            c = warm_greedy(inst.mu, inst.sigma, K, eps=eps)
        else:
            c = warm_qp(inst.mu, inst.Sigma, inst.lam, K, eps=eps)
        top_k = set(np.argsort(-c)[:K].tolist())
        overlap = len(top_k & true_opt)
        picks = sorted(inst.names[i] for i in top_k)
        print(f"{prior:<8} {eps:>5.2f}  {picks!s:<55} {overlap}/{K}")
