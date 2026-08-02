"""
portfolio_copilot.py
=====================
Plain-language explanation of a recommended portfolio, built only from the
structured output this pipeline already produces -- a `Scorecard`
(`portfolio/metrics.py`), the `ObjectiveSpec` it was scored against, and
optional classical/quantum comparison context. Never invents a number that
isn't already sitting in that structured data.

Build note: this module's template-fallback mode was built ahead of the
hackathon build's own Part 6 (it's a dependency of the Part 4 Streamlit
demo, `app.py`), then extended with the LLM-backed mode here in Part 6
itself. `explain_portfolio` never raises: no key set, a live API failure,
or the `anthropic` package being absent all degrade to the same template
path, which is the only thing the demo actually depends on being reliable.

Two modes
---------
1. LLM-backed (`_explain_llm`): reads `ANTHROPIC_API_KEY` from the
   environment -- never hardcoded -- and calls the Anthropic API
   (`claude-opus-5`) with a prompt built from the same structured data the
   template uses, so both modes are grounded in identical numbers.
2. Template fallback (`_explain_template`): rule-based sentences assembled
   directly from the Scorecard/ObjectiveSpec fields. Deterministic,
   offline, no network dependency -- this is what keeps the demo working
   without an API key during judging.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from portfolio.metrics import Scorecard
from portfolio.objective import ObjectiveSpec

NEAR_BOUND_MARGIN = 0.03  # 3 percentage points: "binding or nearly binding"


@dataclass
class QuantumMeta:
    """Extra context that only exists on the quantum path. Every field is
    optional -- the template degrades gracefully to whatever is supplied."""
    matches_exact_optimum: Optional[bool] = None
    p_optimum_equalweight: Optional[float] = None
    p_feasible: Optional[float] = None
    circuit_evals: Optional[int] = None
    wall_clock: Optional[float] = None
    equalweight_target_was_guardrail_feasible: Optional[bool] = None


def explain_portfolio(scorecard: Scorecard, spec: ObjectiveSpec,
                      baseline: Optional[Scorecard] = None,
                      equal_weight_baseline: Optional[Scorecard] = None,
                      quantum_meta: Optional[QuantumMeta] = None) -> str:
    """
    The one entry point the Streamlit app (and anything else) calls.

    scorecard              : the recommended portfolio to explain.
    baseline                : typically the classical EXACT/best-known
                              Scorecard, for a risk/return comparison.
    equal_weight_baseline    : typically the 1/N Scorecard.
    quantum_meta             : set only when `scorecard` came from the QAOA
                              path; adds concentration/timing/mechanism notes.

    Tries the LLM-backed mode if `ANTHROPIC_API_KEY` is set; falls back to
    the template on any failure (including "not implemented yet"), so this
    function always returns a usable explanation and never raises.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    template = _explain_template(scorecard, spec, baseline, equal_weight_baseline, quantum_meta)
    if not api_key:
        return template
    try:
        return _explain_llm(scorecard, spec, baseline, equal_weight_baseline, quantum_meta, api_key)
    except Exception as e:
        note = (f"\n\n*(LLM explanation unavailable this run — "
                f"{type(e).__name__}: {e}. Showing the template fallback above instead.)*")
        return template + note


def _structured_payload(scorecard: Scorecard, spec: ObjectiveSpec,
                        baseline: Optional[Scorecard],
                        equal_weight_baseline: Optional[Scorecard],
                        quantum_meta: Optional[QuantumMeta]) -> dict:
    """The one structured summary both modes explain from -- template and
    LLM see identical numbers, so neither can drift from the other."""
    held = [{"ticker": spec._name(i), "weight": round(float(scorecard.weights[i]), 6)}
            for i in range(spec.n) if scorecard.weights[i] > 1e-6]
    held.sort(key=lambda d: -d["weight"])

    class_weights = spec.class_weights(scorecard.weights)
    guardrails = {cls: {"weight": round(float(w), 6),
                        "floor": spec.class_guardrails.get(cls, (0.0, 1.0))[0],
                        "cap": spec.class_guardrails.get(cls, (0.0, 1.0))[1]}
                 for cls, w in class_weights.items()}

    payload = {
        "K": spec.K, "n_universe": spec.n, "lambda_risk_aversion": spec.lam,
        "risk_free_rate": spec.risk_free,
        "recommendation": {
            "label": scorecard.label, "holdings": held, "cost": scorecard.cost,
            "expected_return": scorecard.expected_return, "volatility": scorecard.volatility,
            "sharpe": scorecard.sharpe, "concentration_herfindahl": scorecard.concentration,
            "feasible": scorecard.feasible, "violations": scorecard.violations,
            "approx_ratio_vs_best_known": (scorecard.approx_ratio
                                           if np.isfinite(scorecard.approx_ratio) else None),
        },
        "class_guardrails": guardrails,
        "active_extra_terms": {
            "liquidity_floor_active": bool(spec.liquidity is not None and spec.min_liquidity > 0),
            "diversification_active": bool(spec.div_lambda > 0),
            "transaction_cost_active": bool(spec.tx_cost_bps > 0 and spec.w_prev is not None),
        },
    }
    if spec.liquidity is not None and spec.min_liquidity > 0:
        payload["active_extra_terms"]["portfolio_liquidity"] = spec.portfolio_liquidity(scorecard.weights)
        payload["active_extra_terms"]["liquidity_floor"] = spec.min_liquidity
    if spec.div_lambda > 0:
        payload["active_extra_terms"]["diversification_lambda"] = spec.div_lambda
        payload["active_extra_terms"]["equal_weight_concentration"] = 1.0 / max(scorecard.n_held, 1)
    if spec.tx_cost_bps > 0 and spec.w_prev is not None:
        payload["active_extra_terms"]["tx_cost_bps"] = spec.tx_cost_bps
        payload["active_extra_terms"]["tx_cost_contribution"] = spec.transaction_cost(scorecard.weights)

    if baseline is not None:
        payload["classical_baseline"] = {
            "label": baseline.label, "expected_return": baseline.expected_return,
            "volatility": baseline.volatility, "sharpe": baseline.sharpe, "cost": baseline.cost,
        }
    if equal_weight_baseline is not None:
        payload["naive_1_over_n"] = {
            "expected_return": equal_weight_baseline.expected_return,
            "volatility": equal_weight_baseline.volatility, "sharpe": equal_weight_baseline.sharpe,
            "note": f"holds all {spec.n} assets equally, does not respect K={spec.K}",
        }
    if quantum_meta is not None:
        payload["quantum_mechanism"] = {
            "matches_exact_optimum": quantum_meta.matches_exact_optimum,
            "p_optimum_equalweight": quantum_meta.p_optimum_equalweight,
            "p_feasible": quantum_meta.p_feasible,
            "circuit_evals": quantum_meta.circuit_evals,
            "wall_clock_seconds": quantum_meta.wall_clock,
            "equalweight_target_was_guardrail_feasible":
                quantum_meta.equalweight_target_was_guardrail_feasible,
        }
    return payload


_LLM_SYSTEM_PROMPT = """\
You are the portfolio co-pilot for a warm-started XY-mixer QAOA portfolio \
optimizer demo. You will be given ONE JSON object with a recommended \
portfolio allocation and its context (guardrails, a classical baseline, a \
naive 1/N baseline, and -- if the recommendation came from the quantum path \
-- mechanism details).

Write a plain-language explanation for someone watching a live demo, covering:
1. Which assets were picked and roughly why (return/risk trade-off, referencing
   the actual numbers given -- never invent a number not in the JSON).
2. Which class guardrails are binding or nearly binding (within a few points
   of their floor/cap), and whether the recommendation is fully feasible.
3. The risk/return trade-off versus the classical baseline and versus naive
   1/N, if those are present in the JSON.
4. If liquidity/diversification/transaction-cost terms are active, explain
   what they're doing in plain terms.
5. If quantum_mechanism is present, explain what it means in plain terms --
   including the equal-weight-vs-bilevel gap note if
   equalweight_target_was_guardrail_feasible is false.

Rules: use ONLY numbers present in the JSON. Do not fabricate or round in a
misleading direction. Write 4-6 short paragraphs, no headers, no bullet
lists, plain prose suitable for reading aloud during a live demo. Do not
repeat the raw JSON back."""


def _explain_llm(scorecard: Scorecard, spec: ObjectiveSpec,
                 baseline: Optional[Scorecard], equal_weight_baseline: Optional[Scorecard],
                 quantum_meta: Optional[QuantumMeta], api_key: str) -> str:
    """LLM-backed explanation via the Anthropic API. `explain_portfolio`
    catches any exception this raises (including the `anthropic` package
    being missing) and falls back to the template, so callers never need
    to special-case it."""
    import anthropic

    payload = _structured_payload(scorecard, spec, baseline, equal_weight_baseline, quantum_meta)
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-opus-5",
        max_tokens=1024,
        system=_LLM_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(payload, indent=2)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("LLM declined to respond (safety refusal)")
    text = next((b.text for b in response.content if b.type == "text"), "")
    if not text:
        raise RuntimeError("LLM returned no text content")
    return text


# ── template fallback ────────────────────────────────────────────────────

def _fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def _class_bound_notes(spec: ObjectiveSpec, weights: np.ndarray) -> list:
    """Which classes are binding or nearly binding (within NEAR_BOUND_MARGIN
    of either bound), for the held portfolio. Returns plain-English lines."""
    notes = []
    cw = spec.class_weights(weights)
    for cls, w in cw.items():
        lo, hi = spec.class_guardrails.get(cls, (0.0, 1.0))
        if w > hi + 1e-9:
            notes.append(f"- **{cls}** is at {_fmt_pct(w)}, over its {_fmt_pct(hi)} cap "
                        f"(a guardrail violation — see feasibility below).")
        elif w < lo - 1e-9:
            notes.append(f"- **{cls}** is at {_fmt_pct(w)}, under its {_fmt_pct(lo)} floor "
                        f"(a guardrail violation — see feasibility below).")
        elif hi - w <= NEAR_BOUND_MARGIN and hi < 1.0:
            notes.append(f"- **{cls}** is at {_fmt_pct(w)}, close to its {_fmt_pct(hi)} cap "
                        f"({_fmt_pct(hi - w)} of headroom left).")
        elif w - lo <= NEAR_BOUND_MARGIN and lo > 0.0:
            notes.append(f"- **{cls}** is at {_fmt_pct(w)}, close to its {_fmt_pct(lo)} floor "
                        f"({_fmt_pct(w - lo)} above the minimum).")
    return notes


def _explain_template(scorecard: Scorecard, spec: ObjectiveSpec,
                      baseline: Optional[Scorecard],
                      equal_weight_baseline: Optional[Scorecard],
                      quantum_meta: Optional[QuantumMeta]) -> str:
    lines = []

    # ── which assets, and the weights ───────────────────────────────────
    held_pairs = sorted(
        ((spec._name(i), scorecard.weights[i]) for i in range(spec.n) if scorecard.weights[i] > 1e-6),
        key=lambda p: -p[1])
    holdings_str = ", ".join(f"**{t}** ({_fmt_pct(w)})" for t, w in held_pairs)
    lines.append(
        f"**Recommended allocation ({scorecard.n_held} of {spec.n} assets, "
        f"K={spec.K}):** {holdings_str}."
    )

    # ── why: the return/risk/cost trade-off this allocation is scoring on ──
    lines.append(
        f"This portfolio scores a cost of **{scorecard.cost:.6f}** under the shared "
        f"objective (expected return {_fmt_pct(scorecard.expected_return)}, "
        f"volatility {_fmt_pct(scorecard.volatility)}, Sharpe "
        f"{scorecard.sharpe:.3f} at a {spec.risk_free:.1%} risk-free rate) — "
        f"selection was made purely on cost (return minus "
        f"{spec.lam:g}× risk), never on Sharpe, per this repo's selection rule."
    )

    # ── guardrails: binding / near-binding / violated ───────────────────
    bound_notes = _class_bound_notes(spec, scorecard.weights)
    if scorecard.feasible:
        lines.append("**Guardrails:** every class-exposure guardrail is satisfied.")
    else:
        lines.append(
            "**Guardrails:** this allocation is **not fully feasible** — "
            + "; ".join(scorecard.violations) + "."
        )
    if bound_notes:
        lines.append("Class exposure detail:\n" + "\n".join(bound_notes))

    # ── liquidity / diversification / transaction cost, only if active ───
    extra_terms = []
    if spec.liquidity is not None and spec.min_liquidity > 0:
        pl = spec.portfolio_liquidity(scorecard.weights)
        extra_terms.append(
            f"portfolio liquidity is {pl:.3f} against a floor of {spec.min_liquidity:.3f}"
            + (" (binding)" if pl - spec.min_liquidity < 0.02 else ""))
    if spec.div_lambda > 0:
        extra_terms.append(
            f"the diversification regulariser (λ_div={spec.div_lambda:g}) is active — "
            f"concentration (Herfindahl) is {scorecard.concentration:.3f}, vs {1.0/max(scorecard.n_held,1):.3f} "
            f"for equal weighting on the same {scorecard.n_held} names")
    if spec.tx_cost_bps > 0 and spec.w_prev is not None:
        extra_terms.append(
            f"transaction costs are active at {spec.tx_cost_bps:g}bps — turnover vs. the "
            f"previous portfolio contributes {spec.transaction_cost(scorecard.weights):.6f} to cost")
    if extra_terms:
        lines.append("**Active cost terms beyond return/risk:** " + "; ".join(extra_terms) + ".")

    # ── vs. classical baseline and vs. 1/N ───────────────────────────────
    if baseline is not None:
        d_ret = scorecard.expected_return - baseline.expected_return
        d_vol = scorecard.volatility - baseline.volatility
        lines.append(
            f"**Vs. the classical baseline ({baseline.label}):** "
            f"{'a ' + _fmt_pct(abs(d_ret)) + (' higher' if d_ret >= 0 else ' lower') + ' expected return' if abs(d_ret) > 1e-6 else 'the same expected return'}, "
            f"{'a ' + _fmt_pct(abs(d_vol)) + (' higher' if d_vol >= 0 else ' lower') + ' volatility' if abs(d_vol) > 1e-6 else 'the same volatility'}. "
            f"Approximation ratio (cost / best-known cost) is "
            f"{'—' if not np.isfinite(scorecard.approx_ratio) else f'{scorecard.approx_ratio:.4f}'} "
            f"(1.0 = matches the classical optimum exactly)."
        )
    if equal_weight_baseline is not None:
        lines.append(
            f"**Vs. naive 1/N** (holding all {spec.n} assets equally): 1/N gets "
            f"{_fmt_pct(equal_weight_baseline.expected_return)} expected return at "
            f"{_fmt_pct(equal_weight_baseline.volatility)} volatility "
            f"(Sharpe {equal_weight_baseline.sharpe:.3f}), and does not respect the K={spec.K} "
            f"cardinality limit at all — it is a reference point, not a competing candidate."
        )

    # ── quantum-specific mechanism notes ─────────────────────────────────
    if quantum_meta is not None:
        qlines = []
        if quantum_meta.matches_exact_optimum is not None:
            qlines.append(
                "matches the classical exact optimum exactly" if quantum_meta.matches_exact_optimum
                else "does **not** exactly match the classical exact optimum (see approximation ratio above)")
        if quantum_meta.p_optimum_equalweight is not None:
            qlines.append(
                f"the trained circuit placed {_fmt_pct(quantum_meta.p_optimum_equalweight)} of its "
                f"probability mass on its own equal-weight target bitstring")
        if quantum_meta.equalweight_target_was_guardrail_feasible is False:
            qlines.append(
                "notably, that equal-weight target itself violates a class guardrail under equal "
                "weighting (1/K per asset) even though the *same subset*, once reweighted by the "
                "continuous allocator, is guardrail-feasible — a live example of the documented "
                "equal-weight-vs-bilevel surrogate gap (see docs/mathematical_formulation.md §5); "
                "the readout stage's hard feasibility filter correctly refuses to ever report that "
                "subset as-is, which is why this recommendation may differ from the circuit's own "
                "internal training target")
        if quantum_meta.circuit_evals is not None and quantum_meta.wall_clock is not None:
            qlines.append(
                f"training used {quantum_meta.circuit_evals:,} circuit evaluations in "
                f"{quantum_meta.wall_clock:.2f}s")
        if qlines:
            lines.append("**Quantum mechanism notes:** " + "; ".join(qlines) + ".")

    return "\n\n".join(lines)


__all__ = ["explain_portfolio", "QuantumMeta"]
