"""
app.py
======
Streamlit demo: runs the classical benchmark and the warm-started XY-mixer
QAOA pipeline LIVE on a small, fast instance (n=8, K=6 by default — under
3 seconds end to end; n=16 is offered too but is a ~2-minute run, clearly
labeled as such, see docs/results.md §1 for its numbers).

Two data sources, same pipeline: a built-in synthetic universe (n=8/16 from
the registry), or a judge-uploaded price CSV (data.universe_loader.
load_universe_from_csv). Both paths call the exact same build_instance /
run_benchmark / run_row / explain_portfolio functions — the uploaded-CSV
path is not a separate reimplementation, see "Bring your own data" in
README.md for the full format spec and size limits.

Deliberately does NOT recompute the n-scaling / K-scaling sweeps live —
those take from minutes (n<=20) to ~20 minutes (n=31, K=6) per run (see
docs/results.md §2-3). That story is shown from the precomputed plots and
tables in results/ and docs/results.md instead, in the third tab below.

Privacy: an uploaded CSV is read into memory for the duration of the
Streamlit session only. It is never written to disk, never logged, and
never enters the on-disk exact-optimum cache (classical/exact.py) — see
run_benchmark's `cache` parameter and the privacy note next to the
uploaders below.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import io
import math
import os
import time
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=RuntimeWarning)

from classical.compare import run_benchmark
from data.universe_loader import load_universe_from_csv
from portfolio.metrics import score
from portfolio_qaoa.adapter import optimise_weights
from portfolio_qaoa.run import build_instance, run_row
from portfolio_copilot import QuantumMeta, explain_portfolio

st.set_page_config(page_title="Warm-Dicke XY-Mixer QAOA — Live Demo", layout="wide")

st.title("Warm-started XY-mixer QAOA for cardinality-constrained portfolios")
st.caption(
    "Live demo. Runs the real classical benchmark and quantum (QAOA) pipeline — "
    "nothing here is precomputed or faked. For the data honesty story and every "
    "assumption/constraint this model makes, see the README's *Assumptions & Constraints* "
    "section; for the full n=16 head-to-head and the K-scaling story at n up to 31, see "
    "`docs/results.md`. For the uploaded-CSV format, see README's *Bring your own data*."
)

tab_live, tab_scaling = st.tabs(["Live demo", "Precomputed K-scaling results"])

# ── size gates (shared by both data sources) ────────────────────────────
DENSE_QAOA_MAX_N = 20          # portfolio_qaoa.adapter.build_qaoa_instance's own hard ceiling
C_N_K_WARN_THRESHOLD = 300_000  # "a few hundred thousand" feasible subsets
C_N_K_MS_PER_SOLVE = 2.0        # matches classical/exact.py's own measured rate


def _c_n_k_gate_note(n: int, K: int) -> Optional[str]:
    """None if C(n,K) is small enough for a snappy live demo; otherwise a
    judge-readable note with an estimated classical-enumeration wall-clock,
    at the ~2ms/inner-solve rate classical/allocator.py measures."""
    c = math.comb(n, K)
    if c <= C_N_K_WARN_THRESHOLD:
        return None
    secs = c * C_N_K_MS_PER_SOLVE / 1000
    est = f"{secs:.0f}s" if secs < 60 else (f"{secs/60:.1f} min" if secs < 3600 else f"{secs/3600:.1f} h")
    return (f"C({n},{K}) = {c:,} feasible subsets. Classical exact enumeration alone "
           f"(~{C_N_K_MS_PER_SOLVE:.0f}ms/inner solve) is estimated at ~{est} for this K — "
           f"consider a smaller K for a snappy live demo.")


def _sample_csv_bytes() -> bytes:
    """First 8 tickers, ~100 rows of real synthetic_data_16 price history —
    a realistic example of the expected format, not a placeholder. Built
    fresh on every call (deterministic seed), never cached or written to
    disk."""
    from data.synthetic_data_16 import generate_asset_universe
    u = generate_asset_universe(n_days=150, seed=42)
    sample = u["price_history"].iloc[:100, :8]
    return sample.to_csv().encode("utf-8")


# ── the pipeline itself: ONE function, both data sources call it ────────

def _run_pipeline(prior, eps, p_layers, shots, n_assets=None, universe=None,
                  use_qaoa=True, cache_exact=True):
    """Runs the classical benchmark, then (if use_qaoa) the QAOA training +
    readout, on either a registry universe (universe=None, n_assets given)
    or an already-built universe dict (e.g. from load_universe_from_csv).

    use_qaoa=False skips the quantum step entirely and recommends the
    classical exact optimum instead -- used when n_assets exceeds the dense
    QAOA simulator's n<=20 ceiling (see DENSE_QAOA_MAX_N).
    cache_exact=False disables classical/exact.py's on-disk cache -- always
    False for uploaded data, see the module docstring's privacy note.
    """
    t_classical0 = time.time()
    if universe is not None:
        inst = build_instance(n_assets=universe["n_assets"], K=None, lam=1.2, pen="auto",
                              prior=prior, eps=eps, verbose=False, universe=universe) if use_qaoa else None
        bench_n, bench_K = universe["n_assets"], universe["K"]
    else:
        inst = build_instance(n_assets=n_assets, K=None, lam=1.2, pen="auto",
                              prior=prior, eps=eps, verbose=False)
        bench_n, bench_K = inst["n"], inst["K"]

    res = run_benchmark(n_assets=bench_n, K=bench_K, lam=1.2, budget=9600,
                        verbose=False, universe=universe, cache=cache_exact)
    classical_wall = time.time() - t_classical0

    exact_card = [c for c in res["cards"] if c.label == "EXACT (ground truth)"][0]
    oneN_card = [c for c in res["cards"] if c.label == "1/N (all assets)"][0]
    spec = res["spec"]

    if use_qaoa:
        t_quantum0 = time.time()
        m = run_row(inst, "XY", "warm_dicke", p=p_layers, shots=shots)
        quantum_wall = time.time() - t_quantum0

        s_star = m["polished"].s_star
        subset = sorted(q for q in range(inst["n"]) if (s_star >> q) & 1) if s_star is not None else []
        if subset:
            opt = optimise_weights(inst["adapter"], subset)
            w_full = np.zeros(spec.n)
            for name, wt in (opt["weights"] or {}).items():
                w_full[spec.tickers.index(name)] = wt
        else:
            w_full = np.zeros(spec.n)

        qcard = score(spec, w_full, "QAOA XY+warmDicke (demo)", best_cost=exact_card.cost,
                     inner_solves=m.get("circuit_evals", 0), wall_clock=quantum_wall)

        eq_bits = inst["s_star"]
        eq_subset = [q for q in range(inst["n"]) if (eq_bits >> q) & 1]
        qmeta = QuantumMeta(
            matches_exact_optimum=(set(subset) == set(res["exact"].best_subset)) if subset else False,
            p_optimum_equalweight=m["p_optimum"],
            p_feasible=m["p_feasible"],
            circuit_evals=m.get("circuit_evals", 0),
            wall_clock=quantum_wall,
            equalweight_target_was_guardrail_feasible=spec.feasible_subset(eq_subset),
        )
    else:
        m, qmeta, quantum_wall = None, None, 0.0
        qcard = exact_card
        subset = [i for i in range(spec.n) if exact_card.weights[i] > 1e-6]

    return dict(inst=inst, res=res, m=m, spec=spec, subset=subset,
               qcard=qcard, exact_card=exact_card, oneN_card=oneN_card, qmeta=qmeta,
               classical_wall=classical_wall, quantum_wall=quantum_wall,
               use_qaoa=use_qaoa, n_assets=bench_n)


@st.cache_resource(show_spinner=False)
def _cached_run_builtin(n_assets, prior, eps, p_layers, shots):
    """Built-in-universe path only. Cached across reruns/sessions -- safe,
    since a built-in synthetic universe carries no judge-supplied data.
    Exact enumeration also has its own on-disk cache (classical/exact.py),
    so a fresh app process still benefits from previous runs.
    """
    return _run_pipeline(prior, eps, p_layers, shots, n_assets=n_assets, use_qaoa=True, cache_exact=True)


# ── sidebar controls ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("Data source")
    data_source = st.radio(
        "Data source", options=["Use built-in universe", "Upload your own data"], index=0,
    )

    run_clicked = False
    upload_universe = None
    upload_use_qaoa = True

    if data_source == "Use built-in universe":
        st.header("Instance")
        n_assets = st.radio(
            "Universe size (n)", options=[8, 16], index=0,
            format_func=lambda n: {8: "n=8  (fast — ~2-3s, K=6)",
                                    16: "n=16 (slow — ~2 min, K=8, the docs/results.md head-to-head)"}[n],
            help="Large n/K combinations belong in the precomputed tab, not a live click — n=16 "
                 "is already at the edge of what's reasonable to run live during judging.",
        )
        st.header("Quantum settings")
        prior = st.selectbox("Warm-start prior", options=["qp", "greedy"], index=0,
                             help="WarmQP (current default in the n-scaling sweeps) vs WarmGreedy — "
                                  "see README: a better classical guess does not always mean a "
                                  "better quantum result.")
        eps = st.slider("eps (prior sharpness)", 0.01, 0.45, 0.05, 0.01)
        p_layers = st.slider("Circuit depth p", 1, 3, 2, 1)
        shots = st.slider("Readout shots", 200, 3000, 1000, 100)
        run_clicked = st.button("Run classical + quantum pipeline", type="primary")
        if n_assets == 16 and not run_clicked:
            st.warning("n=16 takes roughly 2 minutes (mostly the QAOA training step).")

    else:
        st.header("Upload your data")
        st.info(
            "🔒 Uploaded data is **not stored or logged**. It is read into memory for this "
            "browser session only and is discarded when the session ends — nothing is written "
            "to disk, printed to a server log, or added to the on-disk result cache."
        )
        st.download_button(
            "⬇ Download sample CSV", data=_sample_csv_bytes(),
            file_name="sample_prices.csv", mime="text/csv",
            help="A real 8-ticker, 100-row slice of this repo's own synthetic ETF data, in the "
                 "exact format load_universe_from_csv() expects.",
        )
        price_file = st.file_uploader(
            "Price CSV (required) — first column: dates; one column per asset; values: price levels",
            type=["csv"],
        )
        class_file = st.file_uploader(
            "Asset-class CSV (optional) — columns: ticker, asset_class, min_weight, max_weight",
            type=["csv"],
        )

        if price_file is not None:
            price_bytes = price_file.getvalue()
            class_bytes = class_file.getvalue() if class_file is not None else None
            try:
                # Discovery load (throwaway K) just to learn n_assets so the
                # K slider below can be bounded correctly.
                discover = load_universe_from_csv(
                    io.BytesIO(price_bytes), K=None,
                    asset_class_csv=io.BytesIO(class_bytes) if class_bytes else None)
            except ValueError as e:
                st.error(f"Could not load the uploaded CSV:\n\n{e}")
                discover = None

            if discover is not None:
                n_up = discover["n_assets"]
                st.success(f"Loaded {n_up} assets, {discover['config']['n_days']} usable price rows.")
                for note in discover["load_notes"]:
                    st.warning(note)

                k_max = max(2, n_up - 1)
                K_upload = st.slider("K (cardinality)", 2, k_max, min(discover["K"], k_max))

                gate_note = _c_n_k_gate_note(n_up, K_upload)
                if gate_note:
                    st.warning(gate_note)

                upload_use_qaoa = n_up <= DENSE_QAOA_MAX_N
                if not upload_use_qaoa:
                    st.info(
                        f"n={n_up} exceeds the dense QAOA simulator's n<={DENSE_QAOA_MAX_N} ceiling "
                        f"(the same limit the built-in universe path already has at n=16 — "
                        f"see portfolio_qaoa/adapter.py). The classical benchmark will still run "
                        f"on all {n_up} assets and recommend the classical exact optimum; the live "
                        f"QAOA step is skipped for this run."
                    )

                st.header("Quantum settings")
                prior = st.selectbox("Warm-start prior", options=["qp", "greedy"], index=0,
                                     key="prior_upload")
                eps = st.slider("eps (prior sharpness)", 0.01, 0.45, 0.05, 0.01, key="eps_upload")
                p_layers = st.slider("Circuit depth p", 1, 3, 2, 1, key="p_upload")
                shots = st.slider("Readout shots", 200, 3000, 1000, 100, key="shots_upload")

                if st.button("Run classical + quantum pipeline", type="primary", key="run_upload"):
                    try:
                        upload_universe = load_universe_from_csv(
                            io.BytesIO(price_bytes), K=K_upload,
                            asset_class_csv=io.BytesIO(class_bytes) if class_bytes else None)
                        run_clicked = True
                    except ValueError as e:
                        st.error(f"Could not load the uploaded CSV:\n\n{e}")
        else:
            st.caption("Upload a price CSV to continue.")


with tab_live:
    if run_clicked:
        if data_source == "Use built-in universe":
            with st.spinner(f"Running exact enumeration + heuristics, then QAOA training (n={n_assets})..."):
                st.session_state["last_run"] = _cached_run_builtin(n_assets, prior, eps, p_layers, shots)
        else:
            label = "classical benchmark + QAOA training" if upload_use_qaoa else "classical benchmark (QAOA skipped)"
            with st.spinner(f"Running {label} on the uploaded data..."):
                st.session_state["last_run"] = _run_pipeline(
                    prior, eps, p_layers, shots, universe=upload_universe,
                    use_qaoa=upload_use_qaoa, cache_exact=False)

    if "last_run" not in st.session_state:
        st.info("Pick a data source and settings in the sidebar, then click "
                "**Run classical + quantum pipeline**.")
    else:
        d = st.session_state["last_run"]
        inst, res, spec = d["inst"], d["res"], d["spec"]
        qcard, exact_card, oneN_card, qmeta = d["qcard"], d["exact_card"], d["oneN_card"], d["qmeta"]
        use_qaoa = d["use_qaoa"]

        st.subheader(f"Instance: n={d['n_assets']}, K={spec.K}, λ={spec.lam}")
        st.caption(f"Tickers: {', '.join(spec.tickers)}")
        if not use_qaoa:
            st.info("QAOA was skipped for this run (n exceeds the dense simulator's ceiling) — "
                    "the recommendation below is the classical exact optimum.")

        col1, col2 = st.columns([3, 2])

        with col1:
            alloc_title = ("### Recommended allocation (QAOA, reweighted by the shared allocator)"
                           if use_qaoa else "### Recommended allocation (classical exact optimum)")
            st.markdown(alloc_title)
            if d["subset"]:
                held = [(spec._name(i), qcard.weights[i]) for i in d["subset"]]
                held.sort(key=lambda p: -p[1])
                alloc_df = pd.DataFrame(held, columns=["ticker", "weight"]).set_index("ticker")
                st.bar_chart(alloc_df)
                st.dataframe(alloc_df.style.format({"weight": "{:.1%}"}), use_container_width=True)
            else:
                st.error("No feasible sample was read out — try more shots or a different prior.")

            st.markdown("### Class-weight breakdown")
            cw = spec.class_weights(qcard.weights)
            rows = []
            for cls, w in cw.items():
                lo, hi = spec.class_guardrails.get(cls, (0.0, 1.0))
                status = "OK"
                if w > hi + 1e-9:
                    status = "OVER CAP"
                elif w < lo - 1e-9:
                    status = "UNDER FLOOR"
                elif hi - w <= 0.03 or w - lo <= 0.03:
                    status = "near bound"
                rows.append({"class": cls, "weight": w, "floor": lo, "cap": hi, "status": status})
            cw_df = pd.DataFrame(rows).set_index("class")
            st.bar_chart(cw_df[["weight"]])
            st.dataframe(
                cw_df.style.format({"weight": "{:.1%}", "floor": "{:.0%}", "cap": "{:.0%}"}),
                use_container_width=True,
            )

        with col2:
            st.markdown("### Guardrail status")
            if qcard.feasible:
                st.success("All guardrails satisfied.")
            else:
                st.error("Guardrail violation(s):\n" + "\n".join(f"- {v}" for v in qcard.violations))

            st.markdown("### Quality vs. classical benchmark")
            st.metric("Approximation ratio (cost / exact-optimum cost)",
                     f"{qcard.approx_ratio:.4f}" if np.isfinite(qcard.approx_ratio) else "—",
                     help="1.0000 = matches the classical exact optimum exactly.")
            if use_qaoa:
                st.metric("Matches classical exact optimum?",
                         "Yes" if qmeta.matches_exact_optimum else "No")
                st.metric("P(equal-weight target) in trained circuit",
                         f"{qmeta.p_optimum_equalweight:.1%}")
            else:
                st.caption("QAOA-specific metrics are not applicable — this run used the "
                          "classical exact optimum directly.")

            st.markdown("### Wall-clock / inner-solve comparison")
            cmp_labels = ["EXACT (ground truth)", "1/N (all assets)",
                         "greedy_forward (natural stop)",
                         "two_swap_local_search (natural stop)"]
            cmp_rows = [
                {"method": lbl,
                 "wall_clock_s": c.wall_clock, "inner_solves": c.inner_solves,
                 "approx_ratio": c.approx_ratio}
                for lbl in cmp_labels
                for c in res["cards"] if c.label == lbl
            ]
            if use_qaoa:
                cmp_rows.append({"method": "QAOA XY+warmDicke (this run)",
                                "wall_clock_s": d["quantum_wall"],
                                "inner_solves": qcard.inner_solves,
                                "approx_ratio": qcard.approx_ratio})
            cmp_df = pd.DataFrame(cmp_rows).set_index("method")
            st.dataframe(
                cmp_df.style.format({"wall_clock_s": "{:.3f}", "approx_ratio": "{:.4f}"}),
                use_container_width=True,
            )
            qtail = (f" quantum training + readout took {d['quantum_wall']:.2f}s."
                    if use_qaoa else " QAOA was skipped for this run.")
            st.caption(
                f"Classical side (exact enumeration + all heuristics) took "
                f"{d['classical_wall']:.2f}s total;{qtail} At small n, classical enumeration is "
                f"cheap — see docs/results.md §3 for why that flips at n=31, K>=5."
            )

        st.markdown("### Portfolio co-pilot")
        with st.spinner("Generating explanation..."):
            explanation = explain_portfolio(qcard, spec, baseline=exact_card,
                                            equal_weight_baseline=oneN_card, quantum_meta=qmeta)
        st.markdown(explanation)
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.caption(
                "Template-based explanation shown (no `ANTHROPIC_API_KEY` set — the "
                "LLM-backed mode falls back automatically, see `portfolio_copilot.py`)."
            )

with tab_scaling:
    st.markdown(
        "The K-scaling story (n up to 31, K=4/5/6) is **not** recomputed here — a K=6 sweep "
        "at n=31 alone takes on the order of 20-25 minutes just for the classical ground-truth "
        "enumeration (see `docs/results.md` §3). These are the precomputed results from that "
        "sweep, run on the built-in synthetic universes only."
    )
    pdf_path = "results/k_scaling_report.pdf"
    if os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            st.download_button(
                "⬇ Download full K=4/5/6 results report (PDF)", data=f.read(),
                file_name="qaoa_k_scaling_report.pdf", mime="application/pdf",
                help="Generated by make_k_scaling_report_pdf.py directly from the sweep result "
                     "files in results/ — same numbers as this tab and docs/results.md.",
            )
    else:
        st.caption("PDF report not found — run `python make_k_scaling_report_pdf.py` to generate it.")
    scaling_imgs = [
        ("results/k_comparison.png", "Cross-K comparison (K=4 vs 5 vs 6): solution quality and wall-clock vs n"),
        ("results/k4_scaling_trend_fixed.png", "K=4 n-scaling detail"),
        ("results/k5_scaling_trend_fixed.png", "K=5 n-scaling detail"),
        ("results/k6_scaling_trend_fixed.png", "K=6 n-scaling detail"),
    ]
    for path, caption in scaling_imgs:
        try:
            st.image(path, caption=caption, use_container_width=True)
        except Exception:
            st.warning(f"{path} not found — run the sweep scripts first (see README).")
    st.markdown(
        "Full numeric breakdown, including the honest n=31 failure diagnosis (all three "
        "seeds land on different wrong subsets at K=5 and K=6, `p_optimum=0.0` for every "
        "one) is in `docs/results.md` §4."
    )
