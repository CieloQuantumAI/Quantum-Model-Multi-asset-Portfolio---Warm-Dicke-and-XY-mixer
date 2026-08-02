# Team contributions

**Note on how this was compiled:** this repository's git history is two
commits, both under a single committer identity (`Cielo
<cieloquantumai@gmail.com>`) — an initial commit on 2026-07-23 and a second
on 2026-07-29 — so `git log`/`git blame` cannot attribute individual lines
or commits to Bhavishya or Moe specifically; there is no branch or PR
history to cross-check against either. What follows is built from the
task-area split the team provided, cross-checked against **what actually
shipped in each commit** (a real, verifiable signal) wherever that lines
up. Anything more granular than "this file area, in this commit" is marked
`[add specific dates/commits]` for the team to fill in by hand.

## Bhavishya — quantum-hybrid model formulation and testing

**Formulated the quantum-hybrid model:**
- The core QAOA design: warm-started Dicke-state preparation, the
  Trotterized XY ring mixer, and the structural (not penalty-based)
  cardinality guarantee this gives — `portfolio_qaoa/state.py`,
  `circuit.py`, `warmstart.py`, `cost.py`, `optimize.py`, `readout.py`,
  `data.py`, `run.py` (initial commit, 2026-07-23).
- The K-sector simulation backend (`portfolio_qaoa/ksector.py`) — the
  exact, not approximate, $\binom{n}{K}$-scaling statevector engine that
  takes the quantum simulator from an n≈20 dense ceiling to n=63.
- The gamma-init fix in `optimize.py:train_parameters` — diagnosing and
  fixing the failure mode where the old $\gamma,\beta \sim
  \text{Uniform}(0,2)$ initial-simplex sampling was ~1000x too small for
  these instances' cost gaps, causing the optimizer to park at $\beta \to
  0$ (a no-op circuit) — see `docs/mathematical_formulation.md` §7 and
  `scratch_gamma_fix_sanity.py`.
- The bilevel re-ranking step in `portfolio_qaoa/adapter.py`
  (`rerank_candidates`, the `candidates` upgrade path in
  `emit_quantum_result`) that re-solves the true continuous allocation for
  quantum-sampled candidates and closes part of the equal-weight-vs-bilevel
  surrogate gap.
- The adapter bridge itself (`portfolio_qaoa/adapter.py`) that replaced the
  original 6-asset toy instance (`data.py`) with the shared, calibrated ETF
  universes as the quantum pipeline's actual input.

**Tested it:**
- The `verify_*.py` suites: `verify.py` (the original 8-check unit-test
  suite for the numbered-algorithm core, initial commit), `verify_bridge.py`
  (adapter/objective consistency), `verify_ksector.py` (K-sector-vs-dense
  bit-for-bit equivalence, to `1e-12`).
- The `scratch_*.py` diagnostics: `scratch_gamma_fix_sanity.py`,
  `scratch_phase2_invariants.py`, `scratch_phase2_ksector_checks.py`,
  `scratch_phase3_overlap.py`, `scratch_phase5_timing.py`.
- The n-scaling sweeps: `portfolio_qaoa/sweep_config.py`,
  `portfolio_qaoa/sweep_n.py`, and the K=4/5/6 sweep runs whose results are
  written up in `docs/results.md` §2–4, including the diagnosed n=31
  optimization-budget limitation.

`[add specific dates/commits/PRs for the above, if these were tracked in a
separate branch or a project board before being squashed into the two
commits on record here]`

## Cielo and Moe — model testing, classical benchmark, deliverables

**Tested the model:**
- Cross-checking quantum output against a classical ground truth —
  `classical/exact.py`'s exhaustive-enumeration verification path,
  `verify_classical.py`, and `results/test_new_constraints.py` (validating
  the transaction-cost/diversification/liquidity extensions against a real
  n=16 universe).
- The K=5 sweep run and the cross-K comparison plot generated during this
  session (`results/sweep_n_K5_seed{5,6,7}.json`,
  `results/k_comparison.png`), including diagnosing the n=31 seed-fragile
  regression pattern reported in `docs/results.md` §4.

**Built the classical benchmark:**
- The full `classical/` package — `exact.py` (exhaustive ground-truth
  enumeration, the "Tier 0" every other method is measured against),
  `heuristics.py` (greedy forward/backward, relax-and-round, two-swap local
  search, simulated annealing, all at both natural-stop and fixed-budget
  settings), `naive.py` (1/N, 60/40, min-variance, unconstrained reference
  rows), and `compare.py` (the head-to-head table and the honest
  fixed-budget comparison methodology).
- The shared objective and allocator layer — `portfolio/objective.py`
  (`ObjectiveSpec`, the single cost function both pipelines are required to
  use — built specifically to fix the Sharpe-vs-cost selection drift bug
  documented in that module's own docstring), `portfolio/allocator.py` (the
  convex inner-weight solve), `portfolio/metrics.py` (`Scorecard`, the
  corrected log-return compounding).
- The calibrated ETF universes and guardrail machinery —
  `data/universe_loader.py`, `data/synthetic_data_{16,25,31}.py`,
  `data/etf_metadata.py`, `data/guardrails.py`.
- The scaling and comparison plots — `make_sweep_plot.py`,
  `make_sweep_plot_fixed.py`, `make_k_comparison_plot.py`.

**Created the deliverables and presentation:**
- `docs/mathematical_formulation.md`, `docs/results.md`, the consolidated
  Assumptions & Constraints section and AI-assistance disclosure in
  `README.md`, the Streamlit demo (`app.py`), the portfolio co-pilot
  (`portfolio_copilot.py`), and this file — all produced in this build
  session.

`[add specific dates/commits for the classical/ package and data/ layer —
both land in the single 2026-07-29 commit alongside the quantum-side K-sector
and adapter work, so the commit log alone can't separate who wrote which;
add a per-person breakdown by hand if useful for the submission]`

## What the commit history actually shows (for reference)

| commit | date | contents |
|---|---|---|
| `148a0e2` | 2026-07-23 | The original numbered-algorithm quantum core: `portfolio_qaoa/{circuit,cost,data,optimize,readout,run,state,warmstart}.py`, `verify.py`, `README.md` (1,574 lines) |
| `a20918c` | 2026-07-29 | Everything else currently in the repo: the full `classical/` package, `portfolio/` (objective/allocator/metrics), the calibrated ETF `data/` layer, `portfolio_qaoa/{adapter,ksector,sweep_config,sweep_n}.py`, `verify_bridge.py`, `verify_ksector.py`, `verify_classical.py`, all `scratch_*.py` diagnostics, and the K=4 sweep results (8,863 insertions) |

This confirms the two-phase shape of the project (quantum-mechanism core
first, then the classical-benchmark/calibrated-data/scaling-infrastructure
build-out) but, being two single-author commits, cannot substantiate
individual authorship beyond that. If the team wants a granular,
per-person breakdown for the submission, it will need to come from outside
this git history (e.g. a shared doc, chat log, or project board).
