"""SolarCell Sentinel v2 dashboard.   Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

from sentinel import app_data, scoring
from sentinel.config import (
    DATA_PATH,
    DETECTOR_LABELS,
    FONT_FAMILY,
    MODELS_DIR,
    PLOTLY_TEMPLATE,
    PRIORITY_BANDS,
    PRIORITY_COLORS,
    RESULTS_DIR,
    REVIEW_DB,
    REVIEW_STATUSES,
    ROOT,
    TYPE_COLORS,
    TYPE_HELP,
    VERSION,
)
from sentinel.review import ReviewStore

RES = Path(RESULTS_DIR)
FIG = ROOT / "figures"
BUNDLE_PATH = MODELS_DIR / "sentinel_bundle.joblib"

st.set_page_config(
    page_title="SolarCell Sentinel v2",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)
pio.templates.default = PLOTLY_TEMPLATE

st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text()}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------
# cached loaders
# ------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_results(path: str):
    return app_data.load_results(path)


@st.cache_data(show_spinner=False)
def _read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def _read_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_resource(show_spinner=False)
def _get_store(path: str) -> ReviewStore:
    return ReviewStore(path)


@st.cache_resource(show_spinner=False)
def _get_bundle(path: str, mtime: float):
    return scoring.load_bundle(path)


def style_fig(fig, height: int = 340, legend: bool = True, margin_top: int = 46):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        font=dict(family=FONT_FAMILY, size=12, color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=margin_top, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#CBD5E1"),
    )
    fig.update_xaxes(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#EEF2F7", zerolinecolor="#E2E8F0")
    return fig


def kpi(label: str, value: str, sub: str = "", accent: str = "#2A6F97", kind: str = ""):
    kind_cls = f" {kind}" if kind else ""
    st.markdown(
        f"""<div class="kpi{kind_cls}" style="--accent:{accent}">
        <div class="kpi-label">{html.escape(label)}</div>
        <div class="kpi-value">{html.escape(value)}</div>
        <div class="kpi-sub">{html.escape(sub)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def badge(text: str, color: str = "#2A6F97") -> str:
    return f'<span class="badge" style="background:{color}18;color:{color};border:1px solid {color}35">{html.escape(str(text))}</span>'


def fmt_num(x, digits: int = 1, suffix: str = "") -> str:
    try:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return "—"
        return f"{x:,.{digits}f}{suffix}"
    except Exception:
        return str(x)


def fmt_int(x) -> str:
    try:
        return f"{int(x):,}"
    except Exception:
        return "—"


def type_badge(t: str) -> str:
    return badge(t, TYPE_COLORS.get(t, "#64748B"))


def priority_badge(b: str) -> str:
    return badge(b, PRIORITY_COLORS.get(b, "#64748B"))


# ------------------------------------------------------------------------------------------------
# data + sidebar
# ------------------------------------------------------------------------------------------------
if not (RES / "anomaly_results.csv").exists():
    st.error("No results found. Run `python run_pipeline.py` first (about 2-3 minutes).")
    st.stop()

data, summary = _load_results(str(RES))
store = _get_store(str(REVIEW_DB))
if DATA_PATH.exists():
    ds_id = app_data.dataset_id(DATA_PATH)
else:
    ds_id = app_data.dataset_id(RES / "anomaly_results.csv")
data = app_data.attach_reviews(data, store, ds_id)
scored = data[data["scorable"].astype(bool)].copy()

st.sidebar.markdown(
    f"""<div style="padding:2px 0 12px 0">
    <div style="font-size:1.25rem;font-weight:780;letter-spacing:-.02em;color:#0F172A">☀️ SolarCell Sentinel</div>
    <div style="font-size:.76rem;color:#64748B;margin-top:2px">v{VERSION} · perovskite experiment QA</div>
    </div>""",
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Filters")
all_types = [t for t in TYPE_COLORS if t in set(data["anomaly_type"].dropna())]
types = st.sidebar.multiselect(
    "Anomaly type",
    all_types,
    default=all_types,
    key="f_types",
    help="Include Normal and Not scored to see the full dataset.",
)
bands = st.sidebar.multiselect("Priority band", PRIORITY_BANDS, default=PRIORITY_BANDS, key="f_bands")
archs = sorted(data["Cell_architecture"].dropna().unique())
sel_arch = st.sidebar.multiselect("Cell architecture", archs, default=archs, key="f_arch")
comp_options = app_data.composition_options(data, top=80)
sel_comp = st.sidebar.multiselect(
    "Composition (top 80)",
    comp_options,
    default=[],
    key="f_comp",
    help="Leave empty for all compositions.",
)

pce_valid = data["PCE"].dropna()
if len(pce_valid):
    pce_lo = float(np.floor(pce_valid.min() * 2) / 2)
    pce_hi = float(np.ceil(pce_valid.max() * 2) / 2)
    if pce_hi <= pce_lo:
        pce_hi = pce_lo + 1.0
    pce_range = st.sidebar.slider("PCE range (%)", pce_lo, pce_hi, (pce_lo, pce_hi), step=0.5, key="f_pce")
else:
    pce_range = None

_nmax = data["n_models_flagging"].max() if "n_models_flagging" in data else 5
_nmax = 5 if pd.isna(_nmax) else int(_nmax)
n_models = int(summary.get("n_models_available", _nmax) or _nmax)
min_priority = st.sidebar.slider("Minimum review priority", 0, 100, 0, key="f_pr")
min_models = st.sidebar.slider("Min. detectors agreeing", 0, max(n_models, 1), 0, key="f_models")
sel_status = st.sidebar.multiselect("Review status", REVIEW_STATUSES, default=REVIEW_STATUSES, key="f_status")
only_flagged = st.sidebar.toggle("Only flagged records", value=False, key="f_onlyflag")
search = st.sidebar.text_input("Search (row, composition, reason…)", key="f_search")

if st.sidebar.button("Reset filters", use_container_width=True):
    for k in ["f_types", "f_bands", "f_arch", "f_comp", "f_pce", "f_pr", "f_models", "f_status", "f_onlyflag", "f_search"]:
        st.session_state.pop(k, None)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### Dataset")
st.sidebar.caption(
    f"**{len(data):,}** records · **{len(scored):,}** scored\n\n"
    f"**{int(data['is_flagged'].sum()):,}** flagged · **{n_models}** detectors\n\n"
    f"`{ds_id}`"
)
reviewed_n = int((data["review_status"] != "Unreviewed").sum())
st.sidebar.caption(f"Review progress: {reviewed_n:,} decisions saved")
if BUNDLE_PATH.exists():
    st.sidebar.caption(f"Scoring bundle: {BUNDLE_PATH.stat().st_size / 1e6:.1f} MB")
st.sidebar.markdown("---")
st.sidebar.caption("A flag is a lead for a human to check — not a verdict that a cell is defective.")

filtered = app_data.filter_records(
    data,
    types=types,
    priority_bands=bands,
    architectures=sel_arch,
    compositions=sel_comp,
    pce_range=pce_range,
    min_priority=min_priority,
    min_models=min_models,
    review_statuses=sel_status,
    only_flagged=only_flagged,
    search=search,
)
k = app_data.kpis(data, filtered)

# ------------------------------------------------------------------------------------------------
# hero + KPIs
# ------------------------------------------------------------------------------------------------
st.markdown(
    f"""<div class="hero">
      <div class="hero-copy">
        <div class="eyebrow"><span class="dot"></span> OLAP + unsupervised QA · v{VERSION}</div>
        <h1>SolarCell Sentinel</h1>
        <p>Anomaly detection and review triage for <b>{len(data):,}</b> perovskite solar-cell experiment records.
        Five detectors, physics rules, an expected-PCE model and a transparent review priority turn a messy literature
        table into a ranked, explainable list for human inspection.</p>
        <div class="badges">
          <span class="pill">{len(scored):,} scored records</span>
          <span class="pill">{int(data['is_flagged'].sum()):,} flagged</span>
          <span class="pill">{n_models} detectors + consensus</span>
          <span class="pill">live scoring bundle</span>
          <span class="pill">SQLite review log</span>
        </div>
      </div>
      <div class="lattice" aria-hidden="true">
        <div class="cube">
          <span class="face front"></span><span class="face back"></span>
          <span class="face right"></span><span class="face left"></span>
          <span class="face top"></span><span class="face bottom"></span>
          <span class="atom a1"></span><span class="atom a2"></span>
          <span class="atom a3"></span><span class="atom a4"></span>
          <span class="atom a5"></span><span class="atom a6"></span>
          <span class="atom a7"></span><span class="atom a8"></span>
          <span class="core"></span>
        </div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    kpi("Records", fmt_int(k["records"]), "after de-duplication")
with c2:
    kpi("Scored", fmt_int(k["scored"]), "complete J–V metrics", "#2A6F97")
with c3:
    kpi("Flagged", fmt_int(k["flagged"]), "consensus or residual", "#D1495B", "bad")
with c4:
    kpi("Matching filters", fmt_int(k["matching"]), "current selection", "#6D5BD0")
with c5:
    kpi("Critical queue", fmt_int(k["critical"]), "priority ≥ 75", "#B91C1C", "bad")
with c6:
    kpi("Median PCE", fmt_num(k["median_pce"], 1, " %"), "filtered records", "#0F766E", "good")

tabs = st.tabs(
    [
        "Overview",
        "Review queue",
        "Explore",
        "Model lab",
        "Materials & process",
        "Data quality",
        "Score new data",
        "About / method",
    ]
)
tab_over, tab_review, tab_explore, tab_models, tab_mat, tab_quality, tab_new, tab_about = tabs

# ------------------------------------------------------------------------------------------------
# overview
# ------------------------------------------------------------------------------------------------
with tab_over:
    if filtered.empty:
        st.markdown('<div class="empty-state">No records match the current filters. Widen the sidebar selection.</div>', unsafe_allow_html=True)
    else:
        a, b, c = st.columns([1.05, 1.05, 1.2])
        with a:
            st.markdown('<div class="section-title">What kind of anomalies?</div><div class="section-sub">Excludes Normal and Not scored.</div>', unsafe_allow_html=True)
            tc = app_data.type_counts(filtered)
            tc = tc[~tc["type"].isin(["Normal", "Not scored"])]
            if tc.empty:
                st.info("No flagged records in the current filter.")
            else:
                fig = px.pie(
                    tc,
                    values="records",
                    names="type",
                    hole=0.58,
                    color="type",
                    color_discrete_map=TYPE_COLORS,
                )
                fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="%{label}<br>%{value:,} records<extra></extra>")
                fig.add_annotation(text=f"<b>{int(tc.records.sum()):,}</b><br>flags", showarrow=False, font=dict(size=16, color="#0F172A"))
                st.plotly_chart(style_fig(fig, 315, legend=True), use_container_width=True, config={"displayModeBar": False})
        with b:
            st.markdown('<div class="section-title">Triage bands</div><div class="section-sub">Priority blends consensus, rules, agreement, residuals and rarity.</div>', unsafe_allow_html=True)
            pc = app_data.priority_counts(filtered)
            fig = px.bar(
                pc,
                x="band",
                y="records",
                color="band",
                color_discrete_map=PRIORITY_COLORS,
                text="records",
            )
            fig.update_traces(textposition="outside", texttemplate="%{text:,}")
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="records")
            st.plotly_chart(style_fig(fig, 315, legend=False), use_container_width=True, config={"displayModeBar": False})
        with c:
            st.markdown('<div class="section-title">Flag rate by architecture</div><div class="section-sub">Architectures with at least 20 records.</div>', unsafe_allow_html=True)
            ar = filtered.groupby("Cell_architecture")["is_flagged"].agg(rate="mean", n="count").query("n >= 20").sort_values("rate", ascending=False).head(8)
            if ar.empty:
                st.info("Not enough records per architecture.")
            else:
                ar = ar.reset_index()
                fig = px.bar(ar, x="rate", y="Cell_architecture", orientation="h", text=ar["rate"].map(lambda v: f"{v:.1%}"), color="rate", color_continuous_scale="Teal")
                fig.update_layout(coloraxis_showscale=False, xaxis_title="flag rate", yaxis_title="", xaxis_tickformat=".0%")
                fig.update_yaxes(categoryorder="total ascending")
                st.plotly_chart(style_fig(fig, 315, legend=False), use_container_width=True, config={"displayModeBar": False})

        d, e = st.columns([1.65, 1])
        with d:
            st.markdown('<div class="section-title">PCE distribution by record type</div><div class="section-sub">Overlaid histograms; the long low-PCE tail is mostly failed devices.</div>', unsafe_allow_html=True)
            fig = px.histogram(
                filtered,
                x="PCE",
                color="anomaly_type",
                color_discrete_map=TYPE_COLORS,
                nbins=70,
                barmode="overlay",
                opacity=0.62,
            )
            fig.update_layout(xaxis_title="PCE (%)", yaxis_title="records", bargap=0.02)
            st.plotly_chart(style_fig(fig, 330), use_container_width=True, config={"displayModeBar": False})
        with e:
            st.markdown('<div class="section-title">Anomaly scores</div><div class="section-sub">Percentile scores; 100 = most anomalous.</div>', unsafe_allow_html=True)
            scores = filtered[["anomaly_score", "consensus_score"]].melt(var_name="score", value_name="value").dropna()
            fig = px.histogram(scores, x="value", color="score", nbins=50, barmode="overlay", opacity=0.6, color_discrete_sequence=["#94A3B8", "#6D5BD0"])
            fig.update_layout(xaxis_title="score", yaxis_title="records", legend_title="")
            st.plotly_chart(style_fig(fig, 330), use_container_width=True, config={"displayModeBar": False})

        st.markdown('<div class="section-title" style="margin-top:10px">Top records by review priority</div><div class="section-sub">Start here. Open the Review queue tab to inspect and log a decision.</div>', unsafe_allow_html=True)
        show_cols = [
            c for c in [
                "source_row", "anomaly_type", "review_priority", "priority_band", "consensus_score",
                "n_models_flagging", "PCE", "Voc", "Jsc", "FF", "why_flagged", "top_drivers",
                "Cell_architecture", "Perovskite_composition_short_form", "review_status",
            ] if c in filtered.columns
        ]
        top = filtered.sort_values(["review_priority", "consensus_score"], ascending=False)[show_cols].head(30)
        st.dataframe(
            top,
            use_container_width=True,
            hide_index=True,
            height=520,
            column_config={
                "source_row": st.column_config.NumberColumn("row", width="small"),
                "review_priority": st.column_config.ProgressColumn("priority", min_value=0, max_value=100, format="%.0f"),
                "consensus_score": st.column_config.NumberColumn("consensus", format="%.1f"),
                "n_models_flagging": st.column_config.NumberColumn("detectors", width="small"),
                "PCE": st.column_config.NumberColumn("PCE %", format="%.2f"),
                "Voc": st.column_config.NumberColumn("Voc V", format="%.3f"),
                "Jsc": st.column_config.NumberColumn("Jsc", format="%.2f"),
                "FF": st.column_config.NumberColumn("FF", format="%.3f"),
                "why_flagged": st.column_config.TextColumn("why flagged", width="large"),
                "top_drivers": st.column_config.TextColumn("model drivers", width="medium"),
                "review_status": st.column_config.TextColumn("review", width="small"),
            },
        )

        with st.expander("How to read a flag — and what it is not"):
            for t, txt in TYPE_HELP.items():
                if t in ("Normal", "Not scored"):
                    continue
                st.markdown(f"**{type_badge(t)}** &nbsp; {txt}", unsafe_allow_html=True)
            st.caption("A flag is a lead for a human to check. Suspect measurement ≠ defective cell, and Outstanding performer is not proof of a breakthrough.")

# ------------------------------------------------------------------------------------------------
# review queue
# ------------------------------------------------------------------------------------------------
with tab_review:
    st.markdown('<div class="section-title">Human review queue</div><div class="section-sub">Save a status and note per record. Decisions persist in results/reviews.sqlite and can be exported.</div>', unsafe_allow_html=True)
    flag_all = data[data["is_flagged"]]
    reviewed_all = flag_all[flag_all["review_status"] != "Unreviewed"]
    progress = min(1.0, len(reviewed_all) / max(len(flag_all), 1))
    p1, p2 = st.columns([2.2, 1])
    with p1:
        st.progress(progress, text=f"{len(reviewed_all):,} of {len(flag_all):,} flagged records reviewed ({progress:.0%})")
    with p2:
        st.caption(f"All records with a saved decision: **{(data['review_status'] != 'Unreviewed').sum():,}**")
    status_counts = data["review_status"].value_counts()
    cols = st.columns(len(REVIEW_STATUSES))
    for col, status in zip(cols, REVIEW_STATUSES):
        with col:
            st.markdown(
                f"""<div class="kpi" style="--accent:{'#94A3B8' if status == 'Unreviewed' else '#2A6F97'};min-height:76px">
                <div class="kpi-label">{html.escape(status)}</div>
                <div class="kpi-value" style="font-size:1.25rem">{int(status_counts.get(status, 0)):,}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    f1, f2, f3 = st.columns([1, 1.2, 2])
    only_unrev = f1.toggle("Only unreviewed", value=False, key="rq_unrev")
    rq_bands = f2.multiselect("Priority", PRIORITY_BANDS, default=PRIORITY_BANDS, key="rq_bands")
    rq_search = f3.text_input("Search this queue", key="rq_search", placeholder="composition, row number, reason…")

    queue = filtered[filtered["scorable"].astype(bool)].copy()
    if only_unrev:
        queue = queue[queue["review_status"] == "Unreviewed"]
    if rq_bands:
        queue = queue[queue["priority_band"].isin(rq_bands)]
    if rq_search.strip():
        q = rq_search.strip().lower()
        hay = (
            queue["Perovskite_composition_short_form"].fillna("").astype(str) + " "
            + queue["Cell_architecture"].fillna("").astype(str) + " "
            + queue["why_flagged"].fillna("").astype(str) + " "
            + queue["source_row"].astype(str)
        ).str.lower()
        queue = queue[hay.str.contains(q, regex=False)]
    queue = queue.sort_values(["review_priority", "consensus_score"], ascending=False)

    if queue.empty:
        st.markdown('<div class="empty-state">No records in the queue. Widen the filters or switch off “Only unreviewed”.</div>', unsafe_allow_html=True)
    else:
        options = queue["source_row"].head(400).tolist()
        default = st.session_state.get("queue_row", options[0])
        index = options.index(default) if default in options else 0

        def _label(row_id):
            r = queue[queue["source_row"] == row_id].iloc[0]
            pce = r["PCE"]
            return f"#{int(row_id)} · {r['anomaly_type']} · priority {r['review_priority']:.0f} · PCE {pce:.1f}%"

        pick_col, next_col = st.columns([4, 1])
        with pick_col:
            row_id = st.selectbox("Choose a record", options, index=index, format_func=_label, key="queue_row")
        with next_col:
            unreviewed_queue = queue[queue["review_status"] == "Unreviewed"]
            if st.button("Next unreviewed", use_container_width=True, disabled=unreviewed_queue.empty):
                ids = unreviewed_queue["source_row"].tolist()
                current = ids.index(row_id) + 1 if row_id in ids else 0
                st.session_state["queue_row"] = ids[current % len(ids)]
                st.rerun()

        row = queue[queue["source_row"] == row_id].iloc[0]
        left, right = st.columns([1.35, 1])

        with left:
            st.markdown(f"### {type_badge(row['anomaly_type'])} &nbsp; {priority_badge(row['priority_band'])}", unsafe_allow_html=True)
            st.caption(f"source row {int(row['source_row'])} · {row.get('Cell_architecture', '—')} · {row.get('Perovskite_composition_short_form', '—')}")

            gcol, mcol = st.columns([1, 1.6])
            with gcol:
                color = PRIORITY_COLORS.get(row["priority_band"], "#2A6F97")
                fig = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=float(row["review_priority"]) if pd.notna(row["review_priority"]) else 0,
                        number={"suffix": " / 100", "font": {"size": 22}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CBD5E1"},
                            "bar": {"color": color},
                            "bgcolor": "#F1F5F9",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 35], "color": "#E2E8F0"},
                                {"range": [35, 55], "color": "#FEF3C7"},
                                {"range": [55, 75], "color": "#FED7AA"},
                                {"range": [75, 100], "color": "#FECACA"},
                            ],
                        },
                    )
                )
                st.plotly_chart(style_fig(fig, 190, legend=False, margin_top=10), use_container_width=True, config={"displayModeBar": False})
            with mcol:
                st.metric("PCE", fmt_num(row["PCE"], 2, " %"))
                st.metric("Voc", fmt_num(row["Voc"], 3, " V"))
                st.metric("Jsc", fmt_num(row["Jsc"], 2))
                st.metric("FF", fmt_num(row["FF"], 3))
                st.caption(
                    f"Consensus score **{fmt_num(row.get('consensus_score'), 1)}** · "
                    f"detectors **{int(row.get('n_models_flagging', 0))}/{n_models}** · "
                    f"PCE expected **{fmt_num(row.get('pce_expected'), 1, ' %')}**"
                )

            st.markdown(f"**Why flagged**  \n{row.get('why_flagged', '—')}")
            drivers = str(row.get("top_drivers", "") or "")
            if drivers:
                chips = "".join(f'<span class="driver-chip">{html.escape(p.strip())}</span>' for p in drivers.split(";") if p.strip())
                st.markdown(f"**Model drivers**  \n{chips}", unsafe_allow_html=True)

            fired = [
                c.replace("rule_", "").replace("_", " ")
                for c in data.columns
                if c.startswith("rule_") and c not in ("rule_any", "rule_hard_any", "rule_severity")
                and pd.notna(row.get(c, False)) and bool(row.get(c, False))
            ]
            if fired:
                chips = "".join(f'<span class="rule-chip">{html.escape(f)}</span>' for f in fired)
                st.markdown(f"**Physics rules triggered**  \n{chips}", unsafe_allow_html=True)
            else:
                st.caption("No physics/consistency rule triggered.")

            if pd.notna(row.get("pce_residual")):
                direction = "above" if row["pce_residual"] > 0 else "below"
                st.caption(
                    f"Reported PCE is **{abs(row['pce_residual']):.1f} pp {direction}** the materials/process expectation "
                    f"(robust z = {fmt_num(row.get('pce_residual_z'), 1)})."
                )
            if str(row.get("rare_attributes", "") or "").strip():
                st.caption(f"Uncommon choices: {row['rare_attributes']}")

            st.markdown("#### Log a decision")
            current_status = row.get("review_status", "Unreviewed")
            with st.form(key=f"review_form_{int(row_id)}"):
                status = st.selectbox(
                    "Status",
                    REVIEW_STATUSES,
                    index=REVIEW_STATUSES.index(current_status) if current_status in REVIEW_STATUSES else 0,
                    key=f"status_{int(row_id)}",
                )
                note = st.text_area("Note", value=str(row.get("review_note", "") or ""), key=f"note_{int(row_id)}", height=90,
                                    placeholder="e.g. checked Figure 3b: PCE typo, should be 12.4 %")
                reviewer = st.text_input("Reviewer", value=st.session_state.get("reviewer_name", ""), key=f"reviewer_{int(row_id)}")
                submitted = st.form_submit_button("Save review", type="primary", use_container_width=True)
            if submitted:
                try:
                    store.upsert(ds_id, int(row_id), status, note, reviewer)
                    st.session_state["reviewer_name"] = reviewer
                    st.toast(f"Saved review for row {int(row_id)}")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save review: {exc}")

            with st.expander("Full record"):
                rec = row.drop(labels=[c for c in ["is_flagged"] if c in row.index]).dropna()
                st.dataframe(
                    rec.astype(str).rename("value").to_frame().reset_index().rename(columns={"index": "field"}),
                    use_container_width=True,
                    hide_index=True,
                    height=360,
                )

        with right:
            st.markdown('<div class="section-title">Electrical fingerprint</div><div class="section-sub">Robust z-scores against all scored records (|z| > 2.5 is unusual).</div>', unsafe_allow_html=True)
            ecols = ["Voc", "Jsc", "FF", "PCE"]
            med = scored[ecols].median()
            mad = (scored[ecols] - med).abs().median().replace(0, 1e-9) * 1.4826
            z = ((row[ecols].astype(float) - med) / mad).dropna()
            if len(z):
                zdf = z.rename_axis("metric").reset_index(name="z")
                zdf["color"] = np.where(zdf["z"] >= 0, "#D1495B", "#2A6F97")
                fig = px.bar(zdf, x="z", y="metric", orientation="h", color="color", color_discrete_map="identity", text=zdf["z"].map(lambda v: f"{v:+.1f}"))
                fig.update_layout(showlegend=False, xaxis_title="robust z", yaxis_title="")
                fig.add_vline(x=0, line_color="#94A3B8", line_width=1)
                st.plotly_chart(style_fig(fig, 245, legend=False), use_container_width=True, config={"displayModeBar": False})

            st.markdown('<div class="section-title">Nearest records</div><div class="section-sub">Smallest robust-scaled distance in Voc/Jsc/FF/PCE.</div>', unsafe_allow_html=True)
            try:
                neigh = app_data.nearest_neighbors(scored, row, n=6)
                ncols = [c for c in ["source_row", "anomaly_type", "PCE", "Voc", "FF", "distance", "review_status"] if c in neigh.columns]
                st.dataframe(
                    neigh[ncols].round(3),
                    use_container_width=True,
                    hide_index=True,
                    height=230,
                    column_config={
                        "source_row": st.column_config.NumberColumn("row", width="small"),
                        "PCE": st.column_config.NumberColumn("PCE %", format="%.2f"),
                        "Voc": st.column_config.NumberColumn("Voc V", format="%.3f"),
                        "FF": st.column_config.NumberColumn("FF", format="%.3f"),
                        "distance": st.column_config.NumberColumn("distance", format="%.2f"),
                    },
                )
            except Exception:
                st.caption("Neighbour view unavailable for this record.")

            st.markdown('<div class="section-title">Decision log</div>', unsafe_allow_html=True)
            reviews = store.all(ds_id)
            if reviews.empty:
                st.caption("No decisions saved yet.")
            else:
                st.dataframe(reviews.sort_values("updated_at", ascending=False).head(12), use_container_width=True, hide_index=True, height=220)
                st.download_button(
                    "⬇ Export review log (CSV)",
                    reviews.to_csv(index=False).encode(),
                    "sentinel_reviews.csv",
                    "text/csv",
                    use_container_width=True,
                )

# ------------------------------------------------------------------------------------------------
# explore
# ------------------------------------------------------------------------------------------------
with tab_explore:
    st.markdown('<div class="section-title">Explore the electrical space</div><div class="section-sub">Filters from the sidebar apply. Hover for row details; points are sampled for speed when needed.</div>', unsafe_allow_html=True)
    if filtered.empty:
        st.markdown('<div class="empty-state">No records match the current filters.</div>', unsafe_allow_html=True)
    else:
        metric_options = [c for c in ["Voc", "Jsc", "FF", "PCE", "pce_expected", "anomaly_score", "consensus_score", "review_priority", "thickness_nm", "anneal_temp_C"] if c in filtered.columns and filtered[c].notna().any()]
        c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1.2])
        x = c1.selectbox("x", metric_options, index=metric_options.index("Voc") if "Voc" in metric_options else 0, key="ex_x")
        y = c2.selectbox("y", metric_options, index=metric_options.index("PCE") if "PCE" in metric_options else 0, key="ex_y")
        colour = c3.selectbox("Colour by", ["anomaly_type", "priority_band", "review_status", "Cell_architecture"], key="ex_colour")
        clip = c4.toggle("Clip axes to plausible range", value=False, key="ex_clip")
        n_show = st.slider("Maximum points", 500, 12000, min(5000, len(filtered)), step=500, key="ex_n") if len(filtered) > 500 else len(filtered)
        base = filtered.sample(min(n_show, len(filtered)), random_state=0) if len(filtered) > n_show else filtered
        hover = [c for c in ["source_row", "Cell_architecture", "Perovskite_composition_short_form", "why_flagged", "review_status"] if c in base.columns]
        cmap = TYPE_COLORS if colour == "anomaly_type" else (PRIORITY_COLORS if colour == "priority_band" else None)
        fig = px.scatter(base, x=x, y=y, color=colour, color_discrete_map=cmap, hover_data=hover, opacity=0.68)
        if clip:
            plausible = {"Voc": (0, 1.8), "Jsc": (0, 35), "FF": (0, 1.05), "PCE": (0, 34), "pce_expected": (0, 26)}
            if x in plausible:
                fig.update_xaxes(range=list(plausible[x]))
            if y in plausible:
                fig.update_yaxes(range=list(plausible[y]))
        fig.update_traces(marker=dict(size=5, line=dict(width=0)))
        fig.update_layout(xaxis_title=x, yaxis_title=y)
        st.plotly_chart(style_fig(fig, 500), use_container_width=True, config={"displayModeBar": False})

        r1, r2 = st.columns([1.2, 1])
        with r1:
            st.markdown('<div class="section-title">Distribution</div>', unsafe_allow_html=True)
            fig = px.histogram(filtered, x=x, color="anomaly_type", color_discrete_map=TYPE_COLORS, nbins=60, barmode="overlay", opacity=0.62)
            fig.update_layout(xaxis_title=x, yaxis_title="records")
            st.plotly_chart(style_fig(fig, 320), use_container_width=True, config={"displayModeBar": False})
        with r2:
            st.markdown('<div class="section-title">Score correlations</div><div class="section-sub">Spearman, all scored records.</div>', unsafe_allow_html=True)
            corr_cols = [c for c in ["anomaly_score", "lof_score", "ocsvm_score", "ae_score", "elliptic_score", "consensus_score", "review_priority"] if c in scored.columns]
            if len(corr_cols) >= 2:
                corr = scored[corr_cols].corr(method="spearman")
                fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
                fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
                st.plotly_chart(style_fig(fig, 320, legend=False, margin_top=20), use_container_width=True, config={"displayModeBar": False})

        st.markdown('<div class="section-title">PCA view of the electrical space</div><div class="section-sub">Robust-scaled Voc, Jsc, FF, PCE and consistency; sample of the current filter.</div>', unsafe_allow_html=True)
        ed = filtered.dropna(subset=["Voc", "Jsc", "FF", "PCE"]).copy()
        ed = ed.sample(min(4500, len(ed)), random_state=0) if len(ed) > 4500 else ed
        if len(ed) > 10:
            Xs = np.clip(RobustScaler().fit_transform(ed[["Voc", "Jsc", "FF", "PCE", "log_consistency"]].to_numpy(float)), -15, 15)
            Z = PCA(2, random_state=42).fit_transform(Xs)
            pca = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1], "anomaly_type": ed["anomaly_type"].to_numpy(), "review_priority": ed["review_priority"].to_numpy(), "source_row": ed["source_row"].to_numpy()})
            fig = px.scatter(pca, x="PC1", y="PC2", color="anomaly_type", color_discrete_map=TYPE_COLORS, opacity=0.6, hover_data=["source_row", "review_priority"])
            fig.update_traces(marker=dict(size=4))
            st.plotly_chart(style_fig(fig, 420), use_container_width=True, config={"displayModeBar": False})
        else:
            st.caption("Not enough scored records for a PCA view.")

        st.markdown('<div class="section-title">Cohort summary</div>', unsafe_allow_html=True)
        cohort_col = st.selectbox("Group by", ["Cell_architecture", "composition_family", "Perovskite_deposition_procedure", "Perovskite_deposition_solvents"], key="ex_cohort")
        if cohort_col in scored.columns:
            cohort = (
                scored.groupby(cohort_col)
                .agg(records=("source_row", "count"), flag_rate=("is_flagged", "mean"), median_PCE=("PCE", "median"), median_priority=("review_priority", "median"))
                .query("records >= 20")
                .sort_values("flag_rate", ascending=False)
                .head(20)
                .round(3)
                .reset_index()
            )
            st.dataframe(
                cohort,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "flag_rate": st.column_config.ProgressColumn("flag rate", min_value=0, max_value=1, format="%.1%"),
                    "median_PCE": st.column_config.NumberColumn("median PCE %", format="%.2f"),
                    "median_priority": st.column_config.NumberColumn("median priority", format="%.1f"),
                },
            )

# ------------------------------------------------------------------------------------------------
# model lab
# ------------------------------------------------------------------------------------------------
with tab_models:
    st.markdown('<div class="section-title">Model lab</div><div class="section-sub">How the detectors behave, how much they agree, and what validation without ground-truth labels can actually tell us.</div>', unsafe_allow_html=True)
    info = summary.get("detection", {}) or {}
    metrics_path = RES / "detector_metrics.csv"
    metrics = _read_csv(str(metrics_path)) if metrics_path.exists() else pd.DataFrame()
    mm = metrics[metrics["label"] == "rule_any"] if ("label" in metrics.columns and not metrics.empty) else pd.DataFrame()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi("Consensus flags", fmt_int(int(data["flag_consensus"].sum())), f"top {info.get('contamination', 0.02):.1%} budget", "#6D5BD0")
    with c2:
        cr = summary.get("consensus_vs_rules", {})
        kpi("Flags violating a rule", fmt_num(100 * cr.get("share_of_flags_that_are_rule_violations", np.nan), 0, " %"), "physics/consistency", "#D1495B", "bad")
    with c3:
        kpi("Seed stability", fmt_num(summary.get("iforest_seed_stability_jaccard", {}).get("mean", np.nan), 2), "mean Jaccard", "#2A6F97")
    with c4:
        m = info.get("pce_metrics", {}) or {}
        kpi("PCE model R²", fmt_num(m.get("r2_oof", np.nan), 2), f"MAE {fmt_num(m.get('mae_oof', np.nan), 2)} pp", "#0F766E", "good")
    with c5:
        kpi("Models compared", fmt_int(info.get("n_models_available", n_models)), "detectors in consensus", "#475569")

    if not mm.empty:
        st.markdown('<div class="section-title" style="margin-top:8px">Detector quality against weak physics labels</div><div class="section-sub">Rules are a reference, not ground truth. AP/AUC are ranking quality; precision/recall use the current review budget.</div>', unsafe_allow_html=True)
        show = mm[["detector", "n_positive", "average_precision", "roc_auc", "precision_at_budget", "recall_at_budget", "lift_at_budget"]].copy()
        st.dataframe(
            show.round(3),
            use_container_width=True,
            hide_index=True,
            column_config={
                "detector": st.column_config.TextColumn("detector"),
                "n_positive": st.column_config.NumberColumn("rule-labelled", width="small"),
                "average_precision": st.column_config.NumberColumn("AP", format="%.3f"),
                "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                "precision_at_budget": st.column_config.ProgressColumn("precision @ budget", min_value=0, max_value=1, format="%.2f"),
                "recall_at_budget": st.column_config.ProgressColumn("recall @ budget", min_value=0, max_value=1, format="%.2f"),
                "lift_at_budget": st.column_config.NumberColumn("lift", format="%.2f"),
            },
        )
    else:
        st.info("Detector metrics not found. Re-run the pipeline to generate results/detector_metrics.csv.")

    a, b = st.columns([1.1, 1])
    with a:
        st.markdown('<div class="section-title">Detector agreement (Jaccard)</div><div class="section-sub">1.0 = identical flagged sets. Low overlap is expected: the models capture different kinds of oddness.</div>', unsafe_allow_html=True)
        jp = RES / "model_overlap_jaccard.csv"
        if jp.exists():
            jac = _read_csv(str(jp)).set_index("Unnamed: 0")
            jac.index = [DETECTOR_LABELS.get(c.replace("flag_", ""), c) for c in jac.index]
            jac.columns = [DETECTOR_LABELS.get(c.replace("flag_", ""), c) for c in jac.columns]
            fig = px.imshow(jac, color_continuous_scale="Blues", zmin=0, zmax=1, text_auto=".2f", aspect="auto")
            fig.update_layout(xaxis_title="", yaxis_title="", coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, 360, legend=False, margin_top=20), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Agreement matrix not found.")
    with b:
        st.markdown('<div class="section-title">Review budget vs rule purity</div><div class="section-sub">How the flagged set changes as the human budget grows.</div>', unsafe_allow_html=True)
        cp = RES / "contamination_curve.csv"
        if cp.exists():
            curve = _read_csv(str(cp))
            fig = px.line(curve, x="contamination", y="precision_rule", color="model", markers=True)
            fig.update_layout(xaxis_title="review budget", yaxis_title="share of flags that violate a rule", yaxis_tickformat=".0%", xaxis_tickformat=".0%", legend_title="")
            st.plotly_chart(style_fig(fig, 360), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Budget curve not found.")

    c, d = st.columns(2)
    with c:
        st.markdown('<div class="section-title">Consistency ablation</div><div class="section-sub">Does the model only work because it sees the engineered consistency feature?</div>', unsafe_allow_html=True)
        abl = summary.get("consistency_ablation", {})
        if abl:
            ab = pd.DataFrame(abl).T.reset_index().rename(columns={"index": "feature_set"})
            st.dataframe(ab.round(3), use_container_width=True, hide_index=True)
            st.caption("Physics-blind = Voc/Jsc/FF/PCE only. The gap shows how much the consistency term contributes.")
        else:
            st.info("Ablation not found.")
    with d:
        st.markdown('<div class="section-title">PCE baselines</div><div class="section-sub">Out-of-fold performance of the materials/process-only models.</div>', unsafe_allow_html=True)
        pm = info.get("pce_metrics_all", {}) or {}
        if pm:
            rows = [{"model": name, **vals} for name, vals in pm.items()]
            st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True, hide_index=True)
            st.caption(f"Selected for residual flags: **{info.get('pce_model', '—')}**.")
        else:
            st.info("PCE baseline metrics not found.")

    e, f = st.columns([1, 1.3])
    with e:
        st.markdown('<div class="section-title">What drives PCE?</div>', unsafe_allow_html=True)
        imp = info.get("pce_importance", {}) or {}
        if imp:
            ids = pd.Series(imp).head(12).sort_values().rename_axis("feature").reset_index(name="importance")
            fig = px.bar(ids, x="importance", y="feature", orientation="h")
            fig.update_traces(marker_color="#2A6F97")
            fig.update_layout(xaxis_title="importance", yaxis_title="")
            st.plotly_chart(style_fig(fig, 360, legend=False), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Feature importance not found.")
    with f:
        st.markdown('<div class="section-title">Score distribution by detector</div><div class="section-sub">Percentile scores: agreement in rank, not necessarily in threshold.</div>', unsafe_allow_html=True)
        sc_cols = [c for c in ["anomaly_score", "lof_score", "ocsvm_score", "ae_score", "elliptic_score", "consensus_score"] if c in scored.columns]
        if sc_cols:
            long = scored[sc_cols].melt(var_name="detector", value_name="score")
            long["detector"] = long["detector"].map(lambda c: DETECTOR_LABELS.get(c.replace("_score", ""), c))
            fig = px.violin(long, x="detector", y="score", box=True, points=False, color="detector", color_discrete_sequence=px.colors.qualitative.Safe)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="percentile score")
            st.plotly_chart(style_fig(fig, 360, legend=False), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Detector score columns not found.")

    with st.expander("Validation caveats"):
        st.markdown(
            """
- **No ground truth.** The rules are a weak reference: a violation is not proof of error, and rule-clean records can still be wrong.
- **Random-split leakage** in the PCE baseline: records from the same paper can land in both train and test folds, so expected PCE is optimistic.
- **The review budget is not an anomaly rate.** It is a capacity choice; the sensitivity curve shows how the flagged set changes.
- **Consensus is not a probability.** It is the mean percentile rank of five unsupervised scores.
"""
        )

# ------------------------------------------------------------------------------------------------
# materials & process
# ------------------------------------------------------------------------------------------------
with tab_mat:
    st.markdown('<div class="section-title">Materials & process signals</div><div class="section-sub">Associations, not causes. Small categories are noisy; the table shows Bonferroni-adjusted p-values.</div>', unsafe_allow_html=True)
    ep = RES / "enrichment_flagged_iforest.csv"
    if ep.exists():
        enr = _read_csv(str(ep))
        if not enr.empty:
            top = enr.head(12).iloc[::-1]
            top["label"] = top["column"].str.replace("Perovskite_", "", regex=False).str.replace("_stack_sequence", "", regex=False) + ": " + top["category"].astype(str).str[:34]
            fig = px.bar(top, x="lift", y="label", orientation="h", color="lift", color_continuous_scale="Teal")
            fig.add_vline(x=1, line_color="#475569", line_width=1)
            fig.update_layout(coloraxis_showscale=False, xaxis_title="lift (flag rate ÷ overall)", yaxis_title="")
            st.plotly_chart(style_fig(fig, 430, legend=False), use_container_width=True, config={"displayModeBar": False})
            show_cols = ["column", "category", "n_records", "n_flagged", "flag_rate", "lift", "p_adj", "rate_ci_low", "rate_ci_high"]
            st.dataframe(
                enr[show_cols].head(30).round(4),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "flag_rate": st.column_config.ProgressColumn("flag rate", min_value=0, max_value=1, format="%.1%"),
                    "lift": st.column_config.NumberColumn("lift", format="%.2f"),
                    "p_adj": st.column_config.NumberColumn("p adj.", format="%.2e"),
                    "rate_ci_low": st.column_config.NumberColumn("CI low", format="%.3f"),
                    "rate_ci_high": st.column_config.NumberColumn("CI high", format="%.3f"),
                },
            )
        else:
            st.info("No enrichment results.")
    else:
        st.info("Enrichment table not found. Re-run the pipeline.")

    st.markdown('<div class="section-title" style="margin-top:8px">Live cohort explorer</div><div class="section-sub">Computed from all scored records (stable across sidebar filters).</div>', unsafe_allow_html=True)
    m1, m2 = st.columns([1.4, 1])
    cat = m1.selectbox(
        "Group by",
        ["composition_family", "Cell_architecture", "Perovskite_composition_short_form", "Perovskite_deposition_procedure", "Perovskite_deposition_solvents", "ETL_stack_sequence", "HTL_stack_sequence", "Backcontact_stack_sequence", "Perovskite_additives_compounds"],
        key="mat_cat",
    )
    min_n = m2.slider("Minimum records per category", 10, 300, 30, step=10, key="mat_minn")
    if cat in scored.columns:
        g = scored.groupby(cat)["is_flagged"].agg(n="count", flagged="sum")
        g = g[g["n"] >= min_n].copy()
        overall = float(scored["is_flagged"].mean())
        g["flag_rate"] = g["flagged"] / g["n"]
        g["lift"] = g["flag_rate"] / max(overall, 1e-9)
        g["median_PCE"] = scored.groupby(cat)["PCE"].median()
        g = g.sort_values("lift", ascending=False).head(18).reset_index()
        if g.empty:
            st.info("No category reaches the minimum count.")
        else:
            fig = px.bar(g.iloc[::-1], x="lift", y=cat, orientation="h", text=g.iloc[::-1]["flag_rate"].map(lambda v: f"{v:.1%}"), color="lift", color_continuous_scale="Teal")
            fig.add_vline(x=1, line_color="#475569", line_width=1)
            fig.update_layout(coloraxis_showscale=False, xaxis_title="lift", yaxis_title="")
            st.plotly_chart(style_fig(fig, 400, legend=False), use_container_width=True, config={"displayModeBar": False})
            st.dataframe(
                g.round(3),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "flag_rate": st.column_config.ProgressColumn("flag rate", min_value=0, max_value=1, format="%.1%"),
                    "lift": st.column_config.NumberColumn("lift", format="%.2f"),
                    "median_PCE": st.column_config.NumberColumn("median PCE %", format="%.2f"),
                },
            )

    st.markdown('<div class="section-title">Most unusual material/process combinations</div><div class="section-sub">Flagged by the separate process-combination Isolation Forest.</div>', unsafe_allow_html=True)
    pu = scored[scored["flag_process_unusual"].astype(bool)].sort_values("process_score", ascending=False)
    if pu.empty:
        st.info("No process-combination flags.")
    else:
        cols = [c for c in ["source_row", "anomaly_type", "process_score", "PCE", "Cell_architecture", "composition_family", "Perovskite_deposition_procedure", "HTL_stack_sequence", "rare_attributes"] if c in pu.columns]
        st.dataframe(pu[cols].head(20).round(3), use_container_width=True, hide_index=True, height=420)

# ------------------------------------------------------------------------------------------------
# data quality
# ------------------------------------------------------------------------------------------------
with tab_quality:
    st.markdown('<div class="section-title">Data quality & cleaning audit</div><div class="section-sub">What was changed before modelling, and why. Every choice is reproducible from sentinel/preprocess.py.</div>', unsafe_allow_html=True)
    ins = summary.get("inspection", {}) or {}
    audit = summary.get("cleaning_audit", {}) or {}
    q1, q2, q3, q4, q5 = st.columns(5)
    with q1:
        kpi("Raw rows", fmt_int(ins.get("n_rows", len(data))), f"{ins.get('n_cols', '—')} columns")
    with q2:
        kpi("Duplicates removed", fmt_int(audit.get("duplicates_removed", 0)), "exact duplicate rows", "#D1495B", "bad")
    with q3:
        kpi("Scorable", fmt_int(audit.get("rows_scorable", len(scored))), "complete J–V metrics", "#0F766E", "good")
    with q4:
        kpi("Not scored", fmt_int(audit.get("rows_not_scorable", len(data) - len(scored))), "missing J–V", "#B45309", "warn")
    with q5:
        kpi("Metrics recovered", fmt_int(sum((audit.get("metrics_derived_from_identity", {}) or {}).values())), "PCE = Voc·Jsc·FF", "#2A6F97")

    a, b = st.columns([1.2, 1])
    with a:
        st.markdown('<div class="section-title">Missing values in the raw file</div>', unsafe_allow_html=True)
        miss = ins.get("missing", {}) or {}
        if miss:
            ms = pd.Series(miss).sort_values(ascending=False).head(18).iloc[::-1]
            fig = px.bar(x=ms.values, y=ms.index, orientation="h", labels={"x": "missing values", "y": ""})
            fig.update_traces(marker_color="#2A6F97")
            st.plotly_chart(style_fig(fig, 400, legend=False), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No missing-value summary in this result set.")
    with b:
        st.markdown('<div class="section-title">Physics rule counts</div>', unsafe_allow_html=True)
        rc = summary.get("rule_flag_counts", {}) or {}
        if rc:
            rdf = pd.Series(rc).sort_values().rename_axis("rule").reset_index(name="records")
            rdf["rule"] = rdf["rule"].str.replace("rule_", "", regex=False).str.replace("_", " ")
            fig = px.bar(rdf, x="records", y="rule", orientation="h")
            fig.update_traces(marker_color="#D1495B")
            st.plotly_chart(style_fig(fig, 400, legend=False), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No rule counts in this result set.")

    qp = RES / "data_quality.csv"
    if qp.exists():
        st.markdown('<div class="section-title">Issue inventory</div>', unsafe_allow_html=True)
        dq = _read_csv(str(qp))
        st.dataframe(
            dq,
            use_container_width=True,
            hide_index=True,
            height=330,
            column_config={
                "share": st.column_config.ProgressColumn("share of rows", min_value=0, max_value=1, format="%.1f%%"),
                "count": st.column_config.NumberColumn("count", format="%d"),
            },
        )

    reasons = audit.get("unscorable_reasons", {}) or {}
    if reasons:
        st.markdown('<div class="section-title">Why records were not scored</div>', unsafe_allow_html=True)
        rdf = pd.Series(reasons).rename_axis("reason").reset_index(name="records")
        st.dataframe(rdf, use_container_width=True, hide_index=True)

    with st.expander("Full cleaning audit (JSON)"):
        st.json(audit)
    st.caption("Out-of-range electrical values are kept and flagged by rules — an impossible value is exactly what the review workflow should surface.")

# ------------------------------------------------------------------------------------------------
# score new data
# ------------------------------------------------------------------------------------------------
with tab_new:
    st.markdown('<div class="section-title">Score a new CSV with the saved bundle</div><div class="section-sub">No retraining: the bundle applies the trained scalers, detectors, thresholds and PCE model to new rows.</div>', unsafe_allow_html=True)
    if not BUNDLE_PATH.exists():
        st.error("No model bundle found. Run `python run_pipeline.py` to create models/sentinel_bundle.joblib.")
    else:
        bundle = _get_bundle(str(BUNDLE_PATH), BUNDLE_PATH.stat().st_mtime)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            kpi("Bundle version", str(bundle.version), bundle.created_at[:10])
        with b2:
            kpi("Detectors", fmt_int(len(bundle.detector_names)), ", ".join(DETECTOR_LABELS.get(n, n) for n in bundle.detector_names[:3]) + ("…" if len(bundle.detector_names) > 3 else ""))
        with b3:
            kpi("Training rows", fmt_int(bundle.training.get("n_train")), f"contamination {bundle.training.get('contamination')}")
        with b4:
            kpi("PCE baseline", str(bundle.pce_model_name or "—"), f"R² {fmt_num((bundle.pce_metrics or {}).get('r2_oof'), 2)}", "#0F766E", "good")

        st.markdown(
            "The upload must contain the same columns as the project dataset, at minimum "
            "`JV_default_Voc`, `JV_default_Jsc`, `JV_default_FF`, `JV_default_PCE`, `JV_measured` and the material/process columns. "
            "Missing optional columns are handled as `Unknown`."
        )
        template = pd.read_csv(DATA_PATH, nrows=0).to_csv(index=False).encode()
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Download CSV template", template, "solarcell_template.csv", "text/csv", use_container_width=True)
        demo = d2.button("Run a 150-row demo from the project data", use_container_width=True)

        up = st.file_uploader("Upload a solar-cell CSV", type="csv", key="live_csv")
        raw_bytes = None
        source_name = "upload"
        if demo:
            st.session_state["live_demo"] = True
        if up is not None:
            st.session_state["live_demo"] = False
            raw_bytes = up.getvalue()
            source_name = getattr(up, "name", "upload.csv")
        elif demo or st.session_state.get("live_demo"):
            raw_bytes = pd.read_csv(DATA_PATH, nrows=150).to_csv(index=False).encode()
            source_name = "demo_150"

        if raw_bytes is not None:
            digest = hashlib.sha1(raw_bytes).hexdigest()
            if st.session_state.get("live_digest") != digest:
                try:
                    with st.spinner("Cleaning and scoring with the saved bundle…"):
                        live = scoring.score_new(pd.read_csv(io.BytesIO(raw_bytes), low_memory=False), bundle)
                    st.session_state["live_digest"] = digest
                    st.session_state["live_result"] = live
                    st.session_state["live_name"] = source_name
                except Exception as exc:
                    st.error(f"Could not score this file: {exc}")
                    st.session_state.pop("live_result", None)
            live = st.session_state.get("live_result")
            if live is not None:
                st.success(f"Scored **{len(live):,}** rows from `{st.session_state.get('live_name', source_name)}`.")
                lsc = live[live["scorable"].astype(bool)]
                l1, l2, l3, l4, l5 = st.columns(5)
                with l1:
                    kpi("Rows", fmt_int(len(live)), "after cleaning")
                with l2:
                    kpi("Scorable", fmt_int(len(lsc)), "complete J–V", "#2A6F97")
                with l3:
                    kpi("Flagged", fmt_int(int(lsc["flag_consensus"].sum())), "consensus flag", "#D1495B", "bad")
                with l4:
                    kpi("Critical", fmt_int(int((lsc["priority_band"] == "Critical").sum())), "priority ≥ 75", "#B91C1C", "bad")
                with l5:
                    known = int(lsc["is_known"].sum()) if "is_known" in lsc else 0
                    kpi("Already in training", fmt_int(known), "overlap check", "#6D5BD0")

                cols = [c for c in ["source_row", "anomaly_type", "review_priority", "priority_band", "consensus_score", "n_models_flagging", "PCE", "Voc", "Jsc", "FF", "why_flagged", "top_drivers"] if c in lsc.columns]
                st.markdown('<div class="section-title">Scored records, highest priority first</div>', unsafe_allow_html=True)
                st.dataframe(
                    lsc.sort_values("review_priority", ascending=False)[cols].head(300),
                    use_container_width=True,
                    hide_index=True,
                    height=440,
                    column_config={
                        "review_priority": st.column_config.ProgressColumn("priority", min_value=0, max_value=100, format="%.0f"),
                        "PCE": st.column_config.NumberColumn("PCE %", format="%.2f"),
                        "Voc": st.column_config.NumberColumn("Voc V", format="%.3f"),
                        "Jsc": st.column_config.NumberColumn("Jsc", format="%.2f"),
                        "FF": st.column_config.NumberColumn("FF", format="%.3f"),
                    },
                )
                st.download_button(
                    "⬇ Download scored results (CSV)",
                    lsc.to_csv(index=False).encode(),
                    "sentinel_new_scored.csv",
                    "text/csv",
                    use_container_width=True,
                )
                st.caption("Flags use the stored thresholds, so a new file does not get forced to 2%. Rows flagged at a different rate are a real signal about the upload.")

# ------------------------------------------------------------------------------------------------
# about
# ------------------------------------------------------------------------------------------------
with tab_about:
    st.markdown('<div class="section-title">Method, definitions and limitations</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
**Pipeline.** Load CSV → inspect and audit → clean (duplicates, text-to-number parsing, fill-factor scale, physics rules) →
build electrical and process features → five unsupervised detectors + consensus → expected-PCE baseline → explain → triage → dashboard.

**Detectors.**
- **Isolation Forest** (primary, 400 trees) on Voc, Jsc, FF, PCE and the log ratio `ln(Voc·Jsc·FF / PCE)`.
- **Local Outlier Factor**, **One-Class SVM**, a small-shot **autoencoder** and **robust covariance** as comparison detectors.
- **Consensus score** = mean percentile rank across the available detectors. It is more stable than any single model.
- **Process-combination Isolation Forest** on frequency-encoded materials/process descriptors, independent of performance.
- **PCE baseline** (Random Forest and gradient boosting compared) predicts PCE from materials/process only; its out-of-fold residual surfaces over/under-performers.
- **K-Means** is exploratory context, not a fault detector.

**Anomaly types.** {type_badge("Suspect measurement")} breaks a physics/consistency rule · {type_badge("Outstanding performer")} beats the materials/process expectation with no rule violation · {type_badge("Low / non-functional")} PCE < 1 % · {type_badge("Unusual combination")} plausible but rare electrical recipe.

**Review priority (0–100).** A transparent weighted blend of consensus score (30 %), rule severity (25 %), detector agreement (15 %), PCE-residual extremity (12 %), process-combination rarity (10 %) and rare categorical choices (8 %). Critical ≥ 75, High 55–74, Medium 35–54, Low < 35.

**Review workflow.** Every decision is stored in `results/reviews.sqlite` keyed by dataset fingerprint and `source_row`, and can be exported as CSV. This is a human-in-the-loop aid, not an automated verdict.

**Known limitations.**
- No ground-truth labels; validation uses physics rules, stability and detector agreement.
- The review budget (default 2 %) is a capacity choice, not an estimated anomaly rate.
- Random-split leakage in the PCE baseline makes expected PCE optimistic for well-represented recipes.
- Fixed thresholds (e.g. the 33.7 % single-junction limit) need updating for tandems.
- A flag is a lead for a human to check.

**Commands.** `python run_pipeline.py` · `streamlit run app.py` · `python build_report.py` · `pytest -q`
"""
    )
    st.markdown('<div class="section-title">Result files</div>', unsafe_allow_html=True)
    files = pd.DataFrame(
        [
            ["results/anomaly_results.csv", "Every row with scores, flags, type, reasons and priority"],
            ["results/flagged_records_report.csv", "Flagged records, highest priority first"],
            ["results/review_queue.csv", "Top 250 records for human review"],
            ["results/detector_metrics.csv", "AP / AUC / precision against weak rule labels"],
            ["results/model_overlap_jaccard.csv", "Pairwise agreement between detectors"],
            ["results/contamination_curve.csv", "Rule purity vs review budget"],
            ["results/enrichment_flagged_iforest.csv", "Material/process enrichment (consensus flags)"],
            ["models/sentinel_bundle.joblib", "Reusable scoring bundle for new CSVs"],
        ],
        columns=["file", "contents"],
    )
    st.dataframe(files, use_container_width=True, hide_index=True)
    with st.expander("Bundle metadata"):
        st.json(bundle.summary() if "bundle" in locals() else {})
    st.caption(f"SolarCell Sentinel v{VERSION} · built from {len(data):,} records · {len(scored):,} scored")
