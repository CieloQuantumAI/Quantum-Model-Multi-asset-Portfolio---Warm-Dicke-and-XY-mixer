# Warm-started XY-mixer QAOA for cardinality-constrained portfolio optimization

A from-scratch NumPy statevector simulator + classical pipeline that picks
exactly `K` of `n` assets by warm-starting a Dicke state from a classical
prior and mixing with a Trotterized ring of XY swaps, so cardinality is
conserved by construction instead of penalized.

**The data is synthetic.** `mu`, `Sigma`, the factor loadings, and every
asset name (`Fin-A`, `Bond-G`, `Gold`, ...) in this repository are invented
for a single made-up 6-asset instance (`portfolio_qaoa/data.py`), not sourced
from any market. Every number in this README is evidence about *mechanism*
(does warm-starting + a weight-conserving mixer concentrate probability on
the true optimum faster than the textbook alternatives?) — not a claim about
real portfolios, and not a competition result.

## How to run

```bash
pip install numpy scipy      # scipy is used only by verify.py, to cross-check the mixer
python verify.py             # unit-test suite, ~5s (actual: ~0.02s)
python -m portfolio_qaoa.run table            # reproduce the full reference table (~25s)
python -m portfolio_qaoa.run gd-comparison    # Nelder-Mead vs gradient-descent negative control
python -m portfolio_qaoa.run sweep-eps --eps-values 0.05 0.15 0.30 0.45
python -m portfolio_qaoa.run sweep-prior --eps-values 0.15 0.30
python -m portfolio_qaoa.run kendall --lam-tilde 3.0
```

All randomness is seeded (`--seed` for the data instance, `--seed-train` for
Nelder-Mead restarts); every command above is bit-for-bit reproducible.

## Layout

```
portfolio_qaoa/
  cost.py        # Alg 1 build_cost_table, brute_force_optimum, Kendall-tau helper
  warmstart.py    # Alg 2 warm_greedy, Alg 3 warm_qp, project_capped_simplex
  state.py        # Alg 4 warm_dicke, + uniform_dicke / warm_product / uniform_state
  circuit.py      # Alg 5-8 cost_layer/xy_ring_mixer/run_circuit/energy, + x_mixer extension
  optimize.py     # Alg 9 nelder_mead, Alg 10 train_parameters, GD negative control, INTERP stub
  readout.py      # Alg 11 readout + metrics
  data.py         # synthetic 6-asset 4-factor instance generator (seeded)
  run.py          # CLI
verify.py         # unit-test suite
```

Every numbered algorithm in the spec has a same-named function you can point
at line-for-line: `build_cost_table` in `cost.py`, `nelder_mead` in
`optimize.py`, and so on. Anything beyond the 11 numbered algorithms (the
plain X-mixer needed for the comparison rows, the CLI, the open-question
stubs) is clearly separated and commented as an extension, not folded into
the load-bearing code.

## Load-bearing design decisions (not changed)

1. **Cardinality is structural, not penalized.** The Trotterized XY ring
   only swaps a held asset for an unheld one, so Hamming weight is conserved
   exactly (verify.py test 2), and `P(exactly K) == 1.0` at every depth for
   every XY + Dicke/warm-Dicke row below. The `(k-K)^2` penalty is deleted
   from the cost table whenever `xy_mode=True` (verify.py test 8).
2. **Nelder-Mead, never gradient descent, for the production optimizer.**
   Implemented from scratch (`optimize.py: nelder_mead`) per the spec's
   coefficients (reflect=1, expand=2, contract=0.5, shrink=0.5) and initial
   simplex construction. `scipy.optimize.minimize` is never called on the
   production path — only `verify.py` imports SciPy, and only to cross-check
   mixer unitaries against `expm`.

## Known defect, carried forward (not fixed)

`cost.py: build_cost_table` uses `c = -ret + lam*sqrt(var)` (volatility, not
variance). This is fine on a statevector simulator — any diagonal is
realizable — but `sqrt` is not a quadratic function of `x`, so it cannot be
compiled to `Z_i` / `Z_iZ_j` rotations on real hardware. Left as `sqrt(var)`
per spec, marked `# TODO(hardware)` at the line, with
`kendall_tau_sqrt_vs_quadratic` provided as a helper to check how well a
quadratic replacement (`-ret + lam_tilde*var`) preserves the ranking of top
portfolios. On the reference instance, `kendall lam_tilde=3.0` gives
**tau = 0.768** — the rankings agree well but not perfectly; nobody has
picked and validated a final `lam_tilde` (open question 3).

## Honest labelling: "Trotterized ring", not "the XY mixer"

Applying the ring's `n` edges sequentially is **not** the same unitary as
`exp(-i*beta*H_XY_ring)`: adjacent edges share a qubit and don't commute.
`verify.py` test 5 confirms this directly against `scipy.linalg.expm`:

| comparison | max element-wise diff |
|---|---|
| X mixer vs `expm(-i*beta*sum X_q)` | 2.5e-16 (machine precision — terms commute) |
| one XY edge vs `expm(-i*beta*H_edge)` | 1.1e-16 (machine precision — a single term) |
| full Trotterized ring vs `expm(-i*beta*H_XY_ring)` | **5.06e-2** at beta=0.3 (real, expected Trotter error) |

The spec's own reference measurement was 3.2e-2; ours differs because the
gap depends on beta and the norm used, not because either measurement is
wrong. Both are legitimate ansaetze; sequential application is what hardware
physically does. Weight conservation holds exactly either way — it's a
different unitary, not a broken one.

## Reference instance

`n=6, K=3, lambda=1.2, P=0.4`, guardrails equity `<=70%`, bonds `>=20%`.
Assets: `Fin-A, Tech-B` (equity), `Bond-G, Bond-H` (bonds), `Gold, Oil-X`
(alt, unconstrained). Data seed **17** (chosen for a clean, well-separated
optimum among the seeds tried — see "Where our reproduction disagrees"
below for what that choice means and doesn't mean).

**Our brute-force optimum: `{Fin-A, Bond-G, Bond-H}`, cost = 0.0480.**
Runner-up `{Tech-B, Bond-G, Bond-H}`, cost = 0.0581, gap = 0.0100.
(`verify.py` test 4 cross-checks this against an independent enumeration of
all C(6,3)=20 subsets; `cost.py: brute_force_optimum` never shares code with
`build_cost_table`.)

## Reproduced table

```
combination                       p   P(opt)  P(feas)  P(exactlyK)  shots@99
----------------------------------------------------------------------------
X + uniform (textbook)            2     5.1%    79.7%        98.9%        88
X + warm product                  2     3.7%    97.4%        97.8%       121
X + Dicke                         1     5.0%    80.0%       100.0%        90
X + Dicke                         2     5.0%    80.0%       100.0%        90
X + Dicke                         3     5.0%    80.0%       100.0%        90
X + warm Dicke                    1     2.4%    99.8%       100.0%       189
X + warm Dicke                    2     2.4%    99.8%       100.0%       189
X + warm Dicke                    3     2.4%    99.8%       100.0%       189
XY + uniform (broken)             2     6.8%    30.2%        31.2%        66
XY + warm product (broken)        3    18.4%    44.5%        48.6%        23
XY + Dicke                        3    62.0%    95.6%       100.0%         5
XY + warm Dicke (OUR MODEL)       2    34.2%    92.2%       100.0%        12
XY + warm Dicke                   1     3.2%    94.3%       100.0%       143
XY + warm Dicke                   3    29.8%    98.4%       100.0%        14
```

Reproduced with `python -m portfolio_qaoa.run table` (default seed 17,
WarmGreedy prior, eps=0.15, Nelder-Mead max_iter=600, fatol=1e-9, R=16,
train seed=5 — the exact settings the spec's "Reference instance and
results" section states). Runtime ~25s.

### Structural facts confirmed exactly

These are claimed in the spec as exact, instance-independent consequences
of the mechanism (not of the specific mu/Sigma), and they check out exactly
on our instance too:

- **`XY + uniform` sits at exactly 20/64 = 31.25%** exactly-K, matching our
  measured 31.2% (rounding). `C(6,3)=20` weight-K bitstrings out of `2^6=64`
  total; since the XY mixer conserves Hamming weight, whatever fraction of
  the uniform start's amplitude begins in the K-sector is trapped there
  forever, at every depth — `[H_XY, N] = 0` shown as an experiment.
- **`X + Dicke` is exactly `1/20 = 5.0%`** at every depth (p=1,2,3, all
  identical to 3 significant figures). The optimizer parks at beta~=0
  because the uniform Dicke state is fully symmetric under the bit-flip
  mixer's action here, so training genuinely finds nothing to exploit —
  confirmed by checking the *initial* (untrained) overlap of `uniform_dicke`
  with the optimum bitstring, which is 5.000% to machine precision, i.e.
  identical to the trained result.
- **`warm_product`'s trapped fraction (48.6%) depends only on `eps`, `K`, `n`
  — not on the instance.** Our measured 48.615...% matches the spec's stated
  48.6% almost to the digit, because this number is a pure combinatorial
  consequence of a K/(n-K) split biased at eps=0.15, independent of mu/Sigma.
- **The winner needs p>=2.** `XY + warm Dicke` collapses to 3.2% at p=1 —
  worse than plain `XY + Dicke` at the same depth (15.0%, measured
  separately) — and only pulls ahead once trained with p=2 layers (34.2%).
  Same qualitative pattern as the spec's own p=1 numbers (1.2% vs 13.7%),
  even though our absolute magnitudes differ.

### Where our reproduction disagrees (reported, not hidden)

Per the working instructions, we did not tune the synthetic generator after
the fact to force a match — these are the actual numbers our instance
produces, reported honestly:

- **The optimal portfolio itself differs.** The spec's worked example is
  `{Fin-A, Bond-G, Gold}` at cost 0.0260, gap +0.0051 to the runner-up. Ours
  is `{Fin-A, Bond-G, Bond-H}` at cost 0.0480, gap +0.0100. In our factor
  model, the two bond assets (`Bond-G`, `Bond-H`) both have very low
  idiosyncratic volatility (2.0-2.5%), and the guardrails only *floor*
  bonds at 20% — there's no cap — so mean-variance optimization at
  `lambda=1.2` freely concentrates in the two lowest-volatility assets
  instead of diversifying into higher-volatility Gold. This is a real,
  defensible property of the objective on our instance, not a bug; a
  different seed (or an explicit bonds cap, which the spec doesn't call
  for) would tell a different story. We swept ~30 seeds by their brute-force
  gap alone (never by downstream quantum results) and picked one with a
  clean, well-separated optimum; see `data.py` / `run.py --seed`.
- **`P(optimum)` for `XY + warm Dicke, p=2` is 34.2%, not 76.9%.** Lower
  concentration is expected on a different instance — it depends on the
  cost landscape's specific shape, not just its qualitative type. All of
  the *shape* claims (needs p>=2, beats every "broken" row, X-mixer rows
  are no-ops) hold; the *magnitude* doesn't transfer.
- **`X + warm Dicke` is not quite an exact no-op here.** The spec claims
  `X + warm Dicke`'s result equals precisely the warm state's initial
  overlap with the optimum (their reported 0.1%). Our warm_dicke state's
  actual initial overlap is 0.075%, but the trained `X + warm Dicke` result
  is 2.4% — Nelder-Mead found a small, real improvement under the X-mixer
  for this (asymmetric, biased) start state, though it still doesn't
  improve further from p=1 to p=3 (all three give 2.4% to 2 sig figs, i.e.
  it still saturates after the first useful rotation). So the
  "no additional depth helps" part of the claim reproduces; the "exactly
  equals initial overlap" part doesn't.
- **Sharper prior does not monotonically win here — it's reversed.** The
  spec's prior-work log claims eps=0.15 -> 86.1%, 0.30 -> 74.9%, 0.45 ->
  56.7% (sharper wins). Our `sweep-eps` on `XY + warm Dicke, p=2` gives:

  ```
    eps  p   P(opt)  P(feas)
   0.15  2    34.2%    92.2%
   0.30  2    39.1%    95.3%
   0.45  2    49.8%    93.7%
  ```

  On our instance the *less* sharp prior does better. We take this as
  supporting evidence for open question 5 ("why a sharper prior wins is
  genuinely unexplained") rather than a contradiction to explain away: it
  suggests the effect isn't universal, and may depend on how the prior's
  bias direction relates to the specific cost landscape.
- **WarmQP is not worse here — it's much better.** The spec's headline
  surprising finding is that WarmQP (a better classical guess) gives worse
  quantum results (8.8%) than WarmGreedy (73.9%). On our instance, WarmQP
  actually picks the exact true optimum as its top-3
  (`{Bond-G, Bond-H, Fin-A}`, 3/3 correct, vs WarmGreedy's 1/3 —
  `{Fin-A, Tech-B, Gold}`), and `sweep-prior` shows WarmQP's quantum result
  (64.2%) beating WarmGreedy's (34.2%) too:

  ```
  prior      eps  p   P(opt)  P(feas)
  greedy    0.15  2    34.2%    92.2%
  qp        0.15  2    64.2%   100.0%
  ```

  We report this plainly rather than picking whichever prior looks better
  and calling it "the model" — see `run.py --prior {greedy,qp}`, both are
  first-class CLI parameters. This is a second, independent illustration
  that the QP-vs-greedy relationship isn't robust across instances (same
  spirit as the eps finding above).

None of this is a defect in the implementation — `verify.py`'s 8
correctness tests all pass, and every *exact* combinatorial claim (20/64,
1/20, 48.6%) reproduces to the digit. What doesn't transfer is the specific
optimization trajectory on a specific, differently-seeded cost landscape,
which is exactly the kind of thing the spec anticipated when it said to
report rather than tune.

## Polished vs. unpolished readout (reported separately, per spec)

At full shot count (`M=1000`) on `XY + warm Dicke, p=2`, both polished and
unpolished already land on the true optimum (34.2% single-shot
concentration is high enough that 1000 samples find it directly): gap = 0.0
for both.

The 2-swap polish only matters when shots are scarce. At `M=3` shots
(`--seed-shots 4`): unpolished best sample has cost 0.0480+0.0314 = 0.0794
(gap 0.0314, i.e. it landed on a mediocre feasible sample); the 2-swap local
search (18 extra cost evaluations, O(K(n-K))=O(9) per pass) finds the true
optimum, closing the gap to 0.0. Polishing is cheap (tens of evaluations)
relative to the thousands of circuit evaluations spent in training, and it
converts "found something feasible" into "found the optimum" even when
shots alone don't concentrate.

## Gradient descent, negative control (comparison table only)

`optimize.py: train_parameters_gd` / `train_parameters_gd_multistart` —
finite-difference gradient descent, never the production optimizer, kept
only to reproduce this comparison:

```
method                           lr  n_iter   R     energy  grad_norm
GD multistart R=8              0.15     120   8     0.0840   2.98e-03
GD multistart R=8              0.15    1000   8     0.0835   1.59e-03
GD multistart R=8              0.05     120   8     0.0841   4.69e-03
GD multistart R=8              0.05    1000   8     0.0838   1.97e-03
GD multistart R=8              0.01     120   8     0.0878   6.77e-02
GD multistart R=8              0.01    1000   8     0.0841   3.38e-03
Nelder-Mead multistart            -     600  16     0.0755          -
```

Same qualitative pattern as the spec (GD parks with a small, nonzero
gradient norm at essentially every setting, and 8-way multi-start doesn't
rescue it), though our absolute GD energy (~0.084) differs from the spec's
0.044 (different instance). Nelder-Mead beats every GD setting. Parameter-
shift gradients on real hardware are still gradient descent and will hit
the same kind of minimum — use COBYLA or SPSA on hardware, not gradients.

## Things previously tried (recorded, not re-litigated)

From the spec's own development log — we did not re-run these ourselves,
they're carried forward as documented prior work:

- Nelder-Mead instead of GD: 0.1% -> 46.8% (1 start); the biggest single
  lever. Confirmed qualitatively above (NM ~0.076 energy vs GD's ~0.084+).
- Multi-start R=16 on top of NM: 46.8% -> 73.9%; helps NM, does nothing for GD.
- XY mixer instead of X + penalty: 5.4% -> 54.8%, ~10x, robust to ansatz choice.
- Deleting the cardinality penalty in XY mode: keeping it would inflate the
  spectrum and shrink the usable range of gamma.
- Sharp bias 0.85/0.15 (eps=0.15): claimed to win monotonically over
  0.55/0.45 on the original instance — **we could not reproduce this
  direction on our instance** (see "Where our reproduction disagrees" above).
- Mean energy, not CVaR, as the final objective: CVaR saturates
  (P(opt) = 10.5/25.3/52.4% at alpha=0.1/0.25/0.5). Not re-implemented here;
  `energy()` is mean energy exactly per Alg 8.
- Ring wrap-edge bug: an early mixer silently skipped edge (n-1, 0), making
  the ring a chain, and it still passed the `<N>` conservation test. We hit
  the same subtlety while writing `verify.py` test 3 — the naive topology
  test (excite qubit 0, check it reaches the last qubit) does *not* catch a
  missing wrap edge either, since the chain edges alone already connect
  qubit 0 to qubit n-1. The version that actually catches it: excite the
  qubit that comes *first* in the ring's edge order but needs the *wrap*
  edge to reach its neighbor in one pass (`s = 1 << (n-1)`, check amplitude
  reaches qubit 0), applied as a **single** mixer call, not repeated ones —
  repeated calls let a chain "walk" the excitation around anyway, silently
  defeating the test. Topology bugs really do hide behind conservation laws
  (and behind loosely-specified topology tests).
- Rank-reshaped cost: 58.5% vs 60.7%, tried and rejected — monotone
  transform, same optimum, equalized gaps, no benefit.

## Open questions (hooks left, not answered)

1. **Prior choice + eps on real/larger data.** `run.py sweep-prior` and
   `sweep-eps` are already generic, seeded CLI commands; scaling to an
   18-asset set only needs a bigger `data.py` generator, not new sweep code.
2. **Complete-graph XY mixer.** `circuit.py: complete_graph_mixer(psi, beta,
   n)` — same interface as `xy_ring_mixer`, currently `raise
   NotImplementedError`. Untested; would mix in O(1) hops instead of O(n) at
   O(n^2) gate cost.
3. **The variance switch (quadratic cost).** `cost.py:
   kendall_tau_sqrt_vs_quadratic` computes rank agreement between the
   current `sqrt(var)` cost and a candidate `lam_tilde*var` quadratic
   replacement; nobody has picked a final `lam_tilde` or validated it beyond
   tau=0.768 at lam_tilde=3.0 on this instance.
4. **INTERP parameter transfer.** `optimize.py:
   interp_transfer_theta(theta, p_target)` linearly interpolates a trained
   schedule to more layers (the standard INTERP heuristic) — untested at
   the spec's target scale (n=10-14 -> n=25-30), which is far past this
   repo's n=6 instance.
5. **Why a sharper, less accurate prior wins (on the original instance).**
   Genuinely unexplained by the spec, and our own eps-sweep (above) found
   the *opposite* direction on a different instance — if anything this
   strengthens the case that it's unexplained rather than resolving it.

**Hardware note carried as a comment, not solved:** biased Dicke state
preparation is an open engineering problem on real hardware. The two
fallbacks noted in the spec — prepare a uniform Dicke state plus one
warm-informed pre-layer, or fall back to post-selection — are not
implemented here (this repo is a statevector simulator), just recorded.

## Unit tests (`verify.py`)

All 8 required checks pass in ~0.02s (well under the ~5s budget):

```
[PASS] 1. ||psi||==1 after every layer
[PASS] 2. <N> conserved by XY mixer
[PASS] 3. wrap edge reaches qubit 0 in one pass
[PASS] 4. brute force matches cost-table argmin
[PASS] 5a. X mixer matches expm(-i*beta*sum X_q)
[PASS] 5b. single XY edge matches expm(-i*beta*H_edge)
[PASS] 5c. full Trotterized ring does NOT match expm (expected)
[PASS] 6. Sigma symmetric and PSD
[PASS] 7. cost_layer leaves |psi|^2 unchanged
[PASS] 8. XY mode cost table has no cardinality penalty
```
