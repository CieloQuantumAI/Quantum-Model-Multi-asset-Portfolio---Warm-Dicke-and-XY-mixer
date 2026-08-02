# Mathematical formulation

**Provenance.** No standalone model-specification document (`model_spec`,
`specification`, `algorithm`, or similar) exists anywhere in this repository
— only source docstrings and `README.md` refer to "the model spec" and
"Algorithm 1" through "Algorithm 11". Those docstrings are themselves the
closest thing to a spec that exists. This document is therefore built
directly from the current implementation (`portfolio/objective.py`,
`portfolio/allocator.py`, `portfolio_qaoa/cost.py`, `state.py`, `circuit.py`,
`warmstart.py`, `ksector.py`, `optimize.py`, `adapter.py`) rather than
transcribed from a source document, and every claim below was checked
against that code, not against a comment's description of it. Where the
code has demonstrably moved past what the numbered-algorithm docstrings
describe, that is called out explicitly in [§7](#7-divergences-from-the-original-11-algorithm-design).

---

## 1. Decision variables

Two representations of the same portfolio are used at different layers of
the pipeline:

- **Discrete selection (outer problem).** A bitstring `s` over `n` assets,
  read bit-by-bit as `x_i = (s >> i) & 1` (`portfolio_qaoa/cost.py:26-28`,
  `data/guardrails.py`). Equivalently, a binary vector
  $x \in \{0,1\}^n$ where $x_i = 1$ means asset $i$ is held.
- **Continuous weights (inner problem).** $w \in \mathbb{R}^n$, the capital
  allocation once a subset is fixed.

The cardinality constraint is:

$$
\sum_{i=1}^n x_i = K
$$

implemented as `bin(s).count("1") == K` wherever selection feasibility is
checked (`data/guardrails.py:130-136`, `portfolio_qaoa/ksector.py`'s sector
enumeration). $K$ is a fixed input (per-universe default, or overridden per
run), not itself optimized.

On the selected subset $S = \{i : x_i = 1\}$, the weight vector must satisfy:

$$
\sum_{i=1}^n w_i = 1, \qquad w_i = 0 \ \forall i \notin S, \qquad
\text{lo}_i \le w_i \le \text{hi}_i \ \forall i \in S
$$

(`portfolio/objective.py:376-407`, `check_weights`). Two weighting regimes
are used depending on which layer is asking:

- **Equal weighting** (the QAOA path and its brute-force cross-check):
  $w_i = x_i / K$ for $i \in S$ — Algorithm 1's original convention
  (`objective.py:503-508`, `equal_weights`).
- **Optimized weighting** (the inner convex solve, [§5](#5-bilevel-structure)):
  $w$ is a free variable within the box/simplex/guardrail constraints, solved
  by `portfolio/allocator.py`.

## 2. The objective function

`portfolio/objective.py`'s own docstring states the project's central design
rule plainly: *"Select by `cost`. Report Sharpe, return and volatility as
metrics. Never select on Sharpe."* `ObjectiveSpec.cost(w)` (lines 287–307) is
the single function every selection decision in the codebase routes through.
As implemented **today**, it is:

$$
\text{cost}(w) \;=\; \underbrace{-\,\mu^\top w}_{\text{return term}}
\;+\; \underbrace{\lambda \cdot \text{risk}(w)}_{\text{risk term}}
\;+\; \underbrace{\text{tx}(w)}_{\text{transaction cost}}
\;+\; \underbrace{\text{div}(w)}_{\text{diversification}}
$$

Guardrail and liquidity terms are **not** in this sum — see below for why.

### Return term

$-\mu^\top w$, where $\mu \in \mathbb{R}^n$ is annualized expected return.
Negated because the pipeline always *minimizes* cost.

### Risk term — two conventions

```python
class RiskMode:
    VOLATILITY = "volatility"
    VARIANCE   = "variance"
```
(`objective.py:53-55`, `risk()` at lines 216-220)

$$
\text{risk}(w) =
\begin{cases}
\sqrt{w^\top \Sigma w} & \text{RiskMode.VOLATILITY (default)} \\[4pt]
w^\top \Sigma w & \text{RiskMode.VARIANCE}
\end{cases}
$$

so the full cost is $-\mu^\top w + \lambda\sqrt{w^\top\Sigma w}$ or
$-\mu^\top w + \tilde\lambda\, w^\top\Sigma w$ respectively. **Why the switch
exists:** the module docstring is explicit that this is a hardware-compilability
concern, not a modeling one — "compiling to $Z_i$ / $Z_iZ_j$ rotations
requires a quadratic cost and `sqrt()` is not quadratic" (`objective.py:30-34`).
On a classical statevector simulator any diagonal cost is realizable, so
VOLATILITY is fine and is the default; VARIANCE exists for a future hardware
target. Switching risk modes changes which portfolio ranks best, so
`calibrate_variance_lambda()` (lines 525-566) re-tunes $\tilde\lambda$ to
best preserve the VOLATILITY ranking and reports a Kendall-$\tau$ agreement
score — the docstring's instruction is "do not eyeball this — run it and
record the number."

### Guardrail penalties — soft in one path, hard in the other

Class-level exposure bounds (e.g. Equity $\in [0.35, 0.65]$, Fixed Income
$\in [0.20, 0.50]$ — `data/guardrails.py:52-57`) are **not** part of
`cost()`. The module docstring states why directly (`objective.py:291-296`):
for continuous allocation, guardrails are **hard constraints** enforced by
the convex solver — a returned portfolio is either feasible or rejected, not
scored with a penalty. The penalty form,
$P \cdot \max(0, w_c - hi_c)^2 + P \cdot \max(0, lo_c - w_c)^2$ summed over
classes $c$, exists **only** in `equal_weight_cost_table` (the QAOA-facing
table, lines 456-460), because the XY mixer has no structural mechanism to
enforce per-class counts (it conserves total Hamming weight, not the count
within each class subgroup). This is an intentional split, not an
inconsistency: hard where a solver can enforce it exactly, soft where the
circuit can only be nudged.

### Transaction costs — soft, in `cost()` everywhere

$$
\text{tx}(w) = \frac{\text{tx\_cost\_bps}}{10^4} \cdot \text{turnover}(w, w_{\text{prev}}), \qquad
\text{turnover}(w, w') = \tfrac{1}{2}\lVert w - w' \rVert_1
$$

(`objective.py:58-71, 222-236`). Off by default ($w_{\text{prev}} = \text{None}$
or $\text{tx\_cost\_bps}=0$). Included directly in `cost()` because, per the
docstring, it is "not a pass/fail limit" — it's a genuine term the problem
asks to be balanced against return and risk, exactly like $\lambda \cdot
\text{risk}(w)$ already is (`objective.py:298-303`). Uses the full
$n$-length weight vectors, so an asset dropped entirely from the new subset
is correctly counted as a full sale even though the inner (fixed-subset)
allocator solve never sees that asset.

### Diversification — soft preference, plus an optional hard cap

$$
\text{div}(w) = \lambda_{\text{div}} \cdot \sum_i w_i^2
$$

the Herfindahl index (`objective.py:238-259`, matches
`portfolio/metrics.py:herfindahl`). A standard convex anti-concentration
regularizer — minimized by equal weighting, maximized by a single-asset
portfolio — off by default ($\lambda_{\text{div}}=0$). Distinct from the
optional **hard** cap `max_concentration`: $\sum_i w_i^2 \le c_{\max}$,
enforced as a real constraint in the allocator (`allocator.py:139-140`), the
same soft/hard split pattern as guardrails. Note explicitly documented as a
no-op for the QAOA equal-weight table: under equal weighting on a fixed $K$,
$\sum_i w_i^2 = K \cdot (1/K)^2 = 1/K$ is a constant, so it cannot change
which *subset* the QAOA prefers, only which *weights* the continuous
allocator picks within a subset (`objective.py:238-254`).

### Liquidity — same hard/soft split as guardrails

Portfolio liquidity is $\ell^\top w$ for a per-asset liquidity score
$\ell \in [0,1]^n$. A floor `min_liquidity` is, in the continuous allocator,
a **hard constraint** $\ell^\top w \ge \text{min\_liquidity}$
(`allocator.py:142-148`); in the QAOA-facing table it is the same quadratic
shortfall penalty pattern as class guardrails,
$P \cdot \max(0, \text{min\_liquidity} - \ell^\top w)^2$
(`objective.py:269-285`). Off by default (`min_liquidity=0.0`).

### Summary table

| term | hard or soft | where enforced | default |
|---|---|---|---|
| return $-\mu^\top w$ | — (always in `cost`) | everywhere | always on |
| risk $\lambda \cdot \text{risk}(w)$ | — (always in `cost`) | everywhere | always on |
| class guardrails | **hard** | allocator (cvxpy constraint) | on |
| class guardrails | **soft** (penalty) | QAOA equal-weight table only | on (mixer can't enforce structurally) |
| transaction cost | soft (in `cost`) | everywhere | **off** (`tx_cost_bps=0`) |
| diversification | soft (in `cost`) | everywhere, real effect only in allocator | **off** (`div_lambda=0`) |
| max concentration | **hard** | allocator only | **off** (`None`) |
| liquidity floor | **hard** | allocator | **off** (`min_liquidity=0`) |
| liquidity floor | soft (penalty) | QAOA equal-weight table only | **off** |

## 3. QUBO/Ising-compatible reformulation: structural, not penalized, cardinality

A standard QUBO encoding of "pick exactly $K$ of $n$" adds a penalty term
$\lambda_c \left(\sum_i x_i - K\right)^2$ to the cost Hamiltonian, and relies
on $\lambda_c$ being large enough that cardinality violations are
energetically disfavored — never *guaranteed*, only made improbable, and a
large $\lambda_c$ distorts the rest of the energy landscape. This project
does not do that. It enforces $\sum_i x_i = K$ **structurally**, via two
cooperating pieces:

1. **Warm-Dicke initial state** (`portfolio_qaoa/state.py:warm_dicke`,
   Algorithm 4). Amplitude is placed only on bitstrings with Hamming weight
   exactly $K$, biased per-asset by a classical prior $c_i$:
   $$
   \lvert\psi_0\rangle \propto \sum_{s:\ \text{popcount}(s)=K}
   \left(\prod_{i \in s} \sqrt{c_i}\right)\!\left(\prod_{i \notin s} \sqrt{1-c_i}\right) \lvert s\rangle
   $$
   This projection is load-bearing, not stylistic: the module docstring notes
   that an *unprojected* warm product state spreads amplitude over every
   Hamming weight, and once the mixer below traps each weight sector, any
   amplitude that starts outside the $K$-sector is lost forever
   (`state.py:1-9`, the "XY + warm product (broken)" comparison row in
   `README.md`).

2. **XY ring mixer** (`portfolio_qaoa/circuit.py:xy_ring_mixer`, Algorithm 6).
   A Trotterized product of nearest-neighbor asset-swap gates around a ring
   (edges $(0,1), (1,2), \dots, (n-1,0)$, including the wrap edge). Each swap
   exchanges "held" and "not held" between two assets, which by construction
   changes *which* assets are held without changing *how many* are held. In
   operator terms, the mixer commutes with the total-excitation operator
   $N = \sum_i \frac{1-Z_i}{2}$: $[H_{XY}, N] = 0$.

Because the cost layer (`cost_layer`, Algorithm 5) is a diagonal phase and
provably leaves $|\psi|^2$ unchanged (`circuit.py:13-16`, verified by
`verify.py` test 7), and the mixer never moves amplitude between
Hamming-weight sectors, the full circuit — cost layer and mixer alternated
for $p$ layers — keeps the state in the $N=K$ sector **at every layer, for
every depth**, starting from a state that begins there. This gives

$$
P(\text{popcount}(s) = K) = 1.0 \quad \text{exactly, by construction}
$$

not approximately and not merely "usually." This is a strictly stronger
guarantee than a penalty term can offer: a penalty makes violations costly,
this makes them *impossible*. The empirical confirmation lives in
`verify.py` test 2 (⟨N⟩ conserved by the XY mixer to `1e-10`) and
`verify_ksector.py` test 5 (⟨N⟩ = K to `1e-12` on the K-sector backend); the
`(k-K)^2` cardinality penalty term is correspondingly deleted from the cost
table whenever `xy_mode=True` (`objective.py:453-454`, `verify.py` test 8).
Class guardrails are a separate story — the ring mixer does *not* conserve
per-class counts, only total count, which is exactly why those guardrails
still need the soft-penalty fallback described in §2.

## 4. The K-sector simulation trick

`portfolio_qaoa/ksector.py` exploits the same conservation law from §3 for a
simulation speedup. Since the weight-$K$ subspace is provably invariant
under the whole circuit, **every amplitude outside it is exactly zero at
every layer**, so storing those zeros is pure waste. `KSectorBackend` stores
only the $\binom{n}{K}$ weight-$K$ amplitudes, built combinatorially (Gosper's
hack, no $2^n$ enumeration ever happens — `ksector.py:49-69`), and
implements the same `cost_layer` / `xy_ring_mixer` / `run_circuit` /
`energy` interface as the dense simulator, restricted to that subspace.

**Why this is exact, not an approximation.** This is explicitly *not* a
compression scheme like a matrix-product-state truncation, which trades
accuracy for a bounded bond dimension. The weight-$K$ subspace is an
*invariant subspace of the dynamics*: the warm-Dicke start lives entirely
inside it (§3), and the mixer — a product of asset-swap gates — cannot map
amplitude out of it. `verify_ksector.py` test 3 is the load-bearing check:
a fully trained circuit gives the same energy on the dense and K-sector
backends to `1e-12` at $n=16$ (where both are cheap enough to compare
directly), and test 4 confirms the full statevectors agree to the same
tolerance before the K-sector engine is trusted at sizes the dense simulator
cannot reach at all.

**The complexity win** is $\binom{n}{K}$ against $2^n$. From the module's
own worked numbers (`ksector.py:24-30`), at $K=4$:

| $n$ | dense $2^n$ | K-sector $\binom{n}{K}$ |
|---|---|---|
| 31 | $2^{31} \approx$ 34 GB | 31,465 states ≈ 0.5 MB |
| 100 | impossible | 3.9M states ≈ 63 MB |

The statevector wall at $n \approx 26$–31 disappears for small, fixed $K$.
It does **not** disappear as $K \to n/2$, where $\binom{n}{K}$ is itself
astronomically large — that is a genuine combinatorial property of the
selection problem, not a limitation of this backend (`ksector.py:29-30`).

## 5. The bilevel structure

The full optimization is nested:

$$
\min_{\substack{S \subseteq \{1,\dots,n\} \\ |S| = K}}
\;\left[\;
\min_{\substack{w:\ \text{supp}(w) \subseteq S \\ \sum w_i = 1,\ \text{lo} \le w \le \text{hi} \\ \text{guardrails, liquidity, } \max\text{-concentration}}}
\text{cost}(w)
\;\right]
$$

- **Outer problem — subset selection.** Either exact enumeration over all
  $\binom{n}{K}$ subsets (the classical benchmark, `classical/exact.py`,
  feasible up to $n \approx 31$), or the warm-started XY-mixer QAOA circuit
  of §3 sampling candidate subsets from $|\psi|^2$.
- **Inner problem — continuous weight allocation**
  (`portfolio/allocator.py:Allocator.solve`). Given a fixed subset, this is
  convex: an SOCP in the VOLATILITY risk mode (`cp.norm(L @ w, 2)`), a QP in
  VARIANCE mode (`cp.sum_squares(L @ w)`), dispatched to CLARABEL and solved
  in roughly 1.5 ms per subset (`allocator.py:40-44`).

**The bridge.** Both halves import and instantiate one shared
`ObjectiveSpec` — `portfolio/objective.py`'s own docstring states directly
why this matters: an earlier version of this codebase had the classical
benchmark select subsets by **maximum Sharpe** while the quantum model
minimized `cost` (return − risk); measured over all 12,870 subsets at
$n=16$ with identical inner weights, those two criteria shared **zero** of
their top 25 subsets (`objective.py:9-19`). The two pipelines were silently
answering different questions. The fix was structural rather than
procedural: one `ObjectiveSpec` class, imported everywhere, so `cost` cannot
independently drift between the quantum phase table
(`equal_weight_cost_table`) and the classical allocator's objective — both
literally call the same `cost_batch` / `risk` / `transaction_cost` /
`diversification_cost` methods.

One gap the shared `ObjectiveSpec` does *not*, by itself, close: the QAOA
circuit samples subsets ranked by **equal-weight** cost
($w_i = x_i/K$, §1), which is a surrogate for the true bilevel-optimal cost
under continuous weights — the two can differ, and the adapter module says
so directly (`adapter.py:285-289`, "*not the bilevel optimum... The
difference is exactly the equal-weight vs weight-optimised gap*"). The
current fix, `adapter.py:rerank_candidates` / `emit_quantum_result`'s
`candidates` argument, re-solves the true continuous allocation for the
top-M quantum-sampled candidates and reorders them by *optimized* cost
before picking a winner (`adapter.py:347-379, 399-406`) — this is the
"bilevel re-ranking" referenced in the task description, and it postdates
the original 11-algorithm design (see §7).

## 6. Notation summary

$$
\begin{aligned}
n &: \text{universe size (number of candidate assets)} \\
K &: \text{cardinality (number of assets to hold)} \\
x &\in \{0,1\}^n, \quad \textstyle\sum_i x_i = K \quad \text{(discrete selection)} \\
w &\in \mathbb{R}^n, \quad \textstyle\sum_i w_i = 1,\ \text{supp}(w) \subseteq \{i : x_i=1\} \quad \text{(continuous weights)} \\
\mu &\in \mathbb{R}^n : \text{annualized expected return} \\
\Sigma &\in \mathbb{R}^{n\times n},\ \Sigma \succeq 0 : \text{annualized covariance} \\
\lambda &: \text{risk-aversion coefficient} \\
\text{cost}(w) &= -\mu^\top w + \lambda \cdot \text{risk}(w) + \text{tx}(w) + \text{div}(w)
\end{aligned}
$$

## 7. Divergences from the original 11-algorithm design

These are flagged explicitly, per the instructions, rather than silently
folded into the prose above as if they were always part of the design:

1. **The gamma-init fix (`optimize.py:train_parameters`).** The docstring
   narrates its own before/after: the original initial-simplex sampling drew
   both $\gamma$ and $\beta$ from $\text{Uniform}(0,2)$; on these portfolio
   instances the feasible cost gaps are tiny (~$5\times10^{-4}$ at $n=16$,
   $K=4$), so resolving the optimum by phase needs $\gamma \sim 1/\text{gap}
   \sim 2000$ — three orders of magnitude larger than the old sampling range
   provided. The optimizer rationally drove $\beta \to 0$, making the
   circuit a no-op that just returns its own warm start. The fix
   (log-uniform $\gamma \in [1, \gamma_{\max}{=}3000]$, $\beta \sim
   \text{Uniform}(0,\pi)$ sampled independently) is a real behavioral change
   to Algorithm 10, not present in the numbered-algorithm description.
2. **Bilevel re-ranking (`adapter.py:rerank_candidates`,
   `emit_quantum_result`'s `candidates` upgrade).** As described in §5, the
   original Algorithms 1–11 only ever handle the equal-weight surrogate
   objective; re-solving the true continuous allocation for multiple
   quantum-sampled candidates and picking the best by optimized cost is an
   addition on top of that design, closing a gap the design left open.
3. **Transaction costs, diversification, and liquidity
   (`portfolio/objective.py`).** All three are explicitly newer additions —
   the module's own comment block labels them "added: transaction costs,
   diversification, liquidity" and notes they all default to off/None so
   that every existing caller and every earlier verification script
   (`verify.py`, `verify_bridge.py`, `verify_classical.py`,
   `verify_ksector.py`) is unaffected unless a caller opts in
   (`objective.py:91-95`). None of these three terms appear in the
   `README.md` reference-instance cost, `-ret + lam*sqrt(var)`.
4. **The penalty-calibration formula (`recommended_penalty`,
   `objective.py:512-520`).** Its own docstring notes "the spec's P=0.4 is
   roughly 12x too small" — but this refers to the *original 6-asset toy
   instance's* hardcoded default ($P=0.4$, still shown as the reference
   instance's setting in `README.md`), not a live bug: the current adapter
   path (`adapter.py:build_qaoa_instance*`) no longer hardcodes $P$ at all —
   it computes $P = \text{penalty\_safety} \cdot \text{spread} \cdot K^2$
   from the actual measured cost spectrum of each universe
   (`adapter.py:33-37, 156`), which is exactly the fix this docstring is
   describing. Reconciled here rather than repeated verbatim.
5. **The volatility → variance risk-mode switch itself** exists in
   `objective.py` today (`RiskMode.VOLATILITY` / `RiskMode.VARIANCE`,
   §2), but `README.md`'s "Known defect, carried forward (not fixed)"
   section still describes only the `sqrt(var)` form as if no quadratic
   alternative exists in code — the switch and `calibrate_variance_lambda`
   have been implemented since that section was written, even though
   nobody has yet picked and validated a production $\tilde\lambda$ (still
   an open question, per that same section and `objective.py`'s
   docstring: "run it and record the number").
