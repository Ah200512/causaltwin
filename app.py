"""CausalTwin: Causal Digital Twin for Industrial Failure Risk & What-If Interventions."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pyvis.network import Network

from src.causal_graph import (
    build_ground_truth_graph,
    discover_causal_graph_pcmci,
    evaluate_graph_structure,
    graph_to_adjacency_list,
)
from src.data import (
    CONTROLLABLE_FEATURES,
    FEATURE_BOUNDS,
    FEATURE_UNITS,
    REQUIRED_FEATURES,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    generate_synthetic_data,
    load_and_preprocess_data,
)
from src.intervention import (
    evaluate_intervention_success,
    recommend_interventions,
    simulate_intervention,
)
from src.modeling import (
    estimate_causal_effects,
    estimate_econml_cate,
    evaluate_effect_accuracy,
    train_failure_risk_model,
)

PALETTE = {
    "coral": "#FF6F61",
    "teal": "#06D6A0",
    "mustard": "#FFC107",
    "navy": "#26547C",
    "slate": "#333333",
    "bg": "#F5F5F5",
}

st.set_page_config(
    page_title="CausalTwin — Causal Digital Twin",
    page_icon=":material/hub:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_synthetic_dataset(n_rows: int, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_df, _ = generate_synthetic_data(n_rows=n_rows, seed=seed)
    # Run through same preprocessing pipeline for consistency
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
        raw_df.to_csv(tmp.name, index=False)
        tmp_path = Path(tmp.name)
    try:
        clean_df, report = load_and_preprocess_data(tmp_path, is_synthetic=True)
    finally:
        tmp_path.unlink(missing_ok=True)
    return clean_df, report


@st.cache_data(show_spinner="Running Tigramite PCMCI causal discovery...")
def _cached_discovery(df: pd.DataFrame, tau_max: int, pc_alpha: float) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    graph, details = discover_causal_graph_pcmci(df, tau_max=tau_max, pc_alpha=pc_alpha)
    return list(graph.edges()), details


@st.cache_resource(show_spinner="Training failure-risk model & estimating causal effects...")
def _cached_models(
    df_hash: str,
    df: pd.DataFrame,
    edges: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    _ = df_hash  # cache key discriminator
    graph = nx.DiGraph()
    graph.add_nodes_from(REQUIRED_FEATURES + [TARGET_COLUMN])
    graph.add_edges_from(edges)

    risk_bundle = train_failure_risk_model(df)
    causal_effects = estimate_causal_effects(df, graph)
    econml_cate = estimate_econml_cate(df, treatment="Temperature", outcome=TARGET_COLUMN)
    return {
        "risk_bundle": risk_bundle,
        "causal_effects": causal_effects,
        "econml_cate": econml_cate,
    }


def _render_pyvis_dag(graph: nx.DiGraph) -> str:
    """Build an interactive PyVis HTML network for the causal DAG."""
    net = Network(height="430px", width="100%", directed=True, bgcolor="#FFFFFF", font_color="#333333")
    net.barnes_hut(gravity=-3200, central_gravity=0.35, spring_length=150)

    for node in graph.nodes():
        is_target = node == TARGET_COLUMN
        color = PALETTE["coral"] if is_target else PALETTE["teal"]
        shape = "diamond" if is_target else "dot"
        size = 28 if is_target else 20
        title = f"{node} (Outcome)" if is_target else f"{node} (Sensor / Parameter)"
        net.add_node(node, label=node, color=color, shape=shape, size=size, title=title)

    for src, dst in graph.edges():
        weight = graph.edges[src, dst].get("weight")
        label = f"{weight:.2f}" if weight is not None else ""
        title = f"{src} -> {dst}" + (f" (strength {weight:.2f})" if weight is not None else "")
        net.add_edge(src, dst, title=title, label=label, color=PALETTE["navy"], arrows="to")

    return net.generate_html()


def _init_session_state() -> None:
    if "sim_row_idx" not in st.session_state:
        st.session_state.sim_row_idx = 0
    if "graph_source" not in st.session_state:
        st.session_state.graph_source = "Ground-Truth DAG"


_init_session_state()

# Header
st.title("CausalTwin")
st.caption("Causal digital twin for industrial failure-risk analysis, counterfactual simulation, and minimal interventions.")

# Sidebar: Data & Causal Graph Configuration
with st.sidebar:
    st.header("Configuration", anchor=False)
    data_mode = st.segmented_control(
        "Dataset source",
        options=["Synthetic sample", "Upload CSV"],
        default="Synthetic sample",
    )

    df: pd.DataFrame | None = None
    data_report: dict[str, Any] = {}

    if data_mode == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload sensor CSV",
            type=["csv"],
            help="Must include MachineLoad, Pressure, ToolWear, Temperature, Vibration, and Failure.",
        )
        if uploaded is not None:
            try:
                df, data_report = load_and_preprocess_data(uploaded, is_synthetic=False)
            except ValueError as err:
                st.error(f"Invalid CSV file: {err}", title="Upload error")
        else:
            st.info("Upload a CSV or switch to Synthetic sample.", title="Waiting for data")
    else:
        n_rows = st.slider("Synthetic rows", min_value=200, max_value=1200, value=600, step=100)
        seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42, step=1)
        df, data_report = _cached_synthetic_dataset(int(n_rows), int(seed))

    st.divider()
    st.subheader("Causal discovery (PCMCI)", anchor=False)
    tau_max = st.slider("Max time lag (hours)", min_value=1, max_value=4, value=2)
    pc_alpha = st.select_slider("Significance alpha", options=[0.01, 0.05, 0.10], value=0.05)

    graph_choice = st.segmented_control(
        "Active causal graph",
        options=["Ground-Truth DAG", "PCMCI Discovered DAG"],
        key="graph_source",
    )

if df is None:
    st.stop()

is_synthetic = bool(data_report.get("is_synthetic", False))
source_badge = "(simulated data)" if is_synthetic else "(uploaded data)"

# Build Ground-Truth and Discovered graphs
truth_graph = build_ground_truth_graph()
disc_edges, disc_details = _cached_discovery(df, tau_max=tau_max, pc_alpha=pc_alpha)
discovered_graph = nx.DiGraph()
discovered_graph.add_nodes_from(REQUIRED_FEATURES + [TARGET_COLUMN])
discovered_graph.add_edges_from(disc_edges)
for edge_info in disc_details.get("lagged_edges", []):
    u, v = edge_info["source"], edge_info["target"]
    if discovered_graph.has_edge(u, v):
        prev = discovered_graph.edges[u, v].get("weight", 0.0)
        discovered_graph.edges[u, v]["weight"] = max(prev, edge_info["strength"])

active_graph = truth_graph if graph_choice == "Ground-Truth DAG" else discovered_graph
if active_graph.number_of_edges() == 0:
    st.warning("Discovered graph has 0 edges; falling back to Ground-Truth DAG for estimation.", title="Empty graph fallback")
    active_graph = truth_graph

df_hash = f"{len(df)}_{data_report.get('failure_rate')}_{graph_choice}_{tau_max}_{pc_alpha}"
model_bundle = _cached_models(df_hash, df, tuple(sorted(active_graph.edges())))
risk_bundle = model_bundle["risk_bundle"]
risk_model = risk_bundle["model"]
causal_effects = model_bundle["causal_effects"]
econml_cate = model_bundle["econml_cate"]

# Main Navigation
view = st.segmented_control(
    "Workspace view",
    options=[
        "Risk Dashboard",
        "Causal Graph",
        "What-If Simulator",
        "Recommendations & Validation",
        "Data View",
    ],
    default="Risk Dashboard",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# VIEW 1: RISK DASHBOARD
# ---------------------------------------------------------------------------
if view == "Risk Dashboard":
    st.subheader(f"Operational risk overview {source_badge}", anchor=False)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Observed failure rate", f"{data_report['failure_rate'] * 100:.1f}%")
    with k2:
        st.metric("Mean temperature", f"{df['Temperature'].mean():.1f} K")
    with k3:
        st.metric("RF model accuracy", f"{risk_bundle['accuracy'] * 100:.1f}%")
    with k4:
        auc_val = risk_bundle["roc_auc"]
        st.metric("RF model ROC-AUC", f"{auc_val:.3f}" if auc_val is not None else "N/A")

    with st.container(border=True):
        st.markdown("**Sensor time series**")
        selected_sensors = st.pills(
            "Select sensors to plot",
            options=REQUIRED_FEATURES,
            default=["Temperature", "Vibration", "MachineLoad"],
            selection_mode="multi",
        )
        if selected_sensors:
            x_axis = df[TIMESTAMP_COLUMN] if TIMESTAMP_COLUMN in df.columns else df.index
            fig = go.Figure()
            series_colors = [PALETTE["coral"], PALETTE["teal"], PALETTE["mustard"], PALETTE["navy"], "#6C757D"]
            for idx, col in enumerate(selected_sensors):
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=df[col],
                        mode="lines",
                        name=f"{col} ({FEATURE_UNITS.get(col, '')})",
                        line={"color": series_colors[idx % len(series_colors)], "width": 2},
                    )
                )
            fail_mask = df[TARGET_COLUMN] == 1
            if fail_mask.any() and selected_sensors:
                first_col = selected_sensors[0]
                fig.add_trace(
                    go.Scatter(
                        x=x_axis[fail_mask] if TIMESTAMP_COLUMN in df.columns else df.index[fail_mask],
                        y=df.loc[fail_mask, first_col],
                        mode="markers",
                        name="Failure event",
                        marker={"color": PALETTE["coral"], "size": 7, "symbol": "x"},
                    )
                )
            fig.update_layout(
                title=f"Sensor trends and failure events {source_badge}",
                xaxis_title="Time" if TIMESTAMP_COLUMN in df.columns else "Sample index",
                yaxis_title="Sensor reading",
                template="plotly_white",
                height=380,
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                margin={"l": 40, "r": 20, "t": 60, "b": 40},
            )
            st.plotly_chart(
                fig,
                width="stretch",
                alt=f"Time-series line chart of {', '.join(selected_sensors)} with failure markers.",
            )
        else:
            st.info("Select at least one sensor above to display trends.")

    with st.container(border=True):
        st.markdown("**Baseline predictive feature importances (correlational)**")
        st.caption("RandomForest feature importances reflect predictive correlation, not necessarily direct causal effect.")
        imp_df = pd.DataFrame(
            [{"Feature": k, "Importance": v} for k, v in risk_bundle["feature_importances"].items()]
        )
        fig_imp = go.Figure(
            go.Bar(
                x=imp_df["Importance"],
                y=imp_df["Feature"],
                orientation="h",
                marker_color=PALETTE["navy"],
            )
        )
        fig_imp.update_layout(
            title="RandomForest feature importance",
            xaxis_title="Gini importance",
            yaxis={"categoryorder": "total ascending"},
            template="plotly_white",
            height=280,
            margin={"l": 40, "r": 20, "t": 45, "b": 35},
        )
        st.plotly_chart(fig_imp, width="stretch", alt="Horizontal bar chart of RandomForest feature importances.")

# ---------------------------------------------------------------------------
# VIEW 2: CAUSAL GRAPH
# ---------------------------------------------------------------------------
elif view == "Causal Graph":
    st.subheader(f"Causal DAG & discovery comparison {source_badge}", anchor=False)

    st.warning(
        "Causal interpretations assume no unobserved confounders (causal sufficiency), faithfulness, and acyclicity. "
        "Estimates are conditional on the selected graph.",
        title="Model assumptions",
    )

    col_dag, col_metrics = st.columns([3, 2])
    with col_dag:
        with st.container(border=True):
            st.markdown(f"**Interactive causal graph: {graph_choice}**")
            st.caption("Teal circles = sensors/parameters; Coral diamond = Failure outcome.")
            dag_html = _render_pyvis_dag(active_graph)
            st.iframe(dag_html, height=450)

    with col_metrics:
        struct_eval = evaluate_graph_structure(discovered_graph, truth_graph)
        with st.container(border=True):
            st.markdown("**Discovery vs. ground-truth metrics**")
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Precision", f"{struct_eval['precision']:.2f}")
                st.metric("SHD (lower is better)", f"{struct_eval['shd']}")
            with m2:
                st.metric("Recall", f"{struct_eval['recall']:.2f}")
                st.metric("F1 score", f"{struct_eval['f1']:.2f}")

            st.caption(f"Matched edges ({len(struct_eval['matched_edges'])}): {struct_eval['matched_edges']}")
            if struct_eval["missing_edges"]:
                st.caption(f"Missing edges: {struct_eval['missing_edges']}")
            if struct_eval["extra_edges"]:
                st.caption(f"Extra edges: {struct_eval['extra_edges']}")

        with st.container(border=True):
            st.markdown("**Active DAG adjacency list**")
            adj = graph_to_adjacency_list(active_graph)
            st.json(adj)

    if disc_details.get("lagged_edges"):
        with st.container(border=True):
            st.markdown("**Discovered lagged & contemporaneous links (Tigramite PCMCI)**")
            lag_df = pd.DataFrame(disc_details["lagged_edges"])
            st.dataframe(lag_df, width="stretch", alt="Table of lagged causal links discovered by PCMCI.")

# ---------------------------------------------------------------------------
# VIEW 3: WHAT-IF SIMULATOR
# ---------------------------------------------------------------------------
elif view == "What-If Simulator":
    st.subheader(f"Counterfactual intervention simulator {source_badge}", anchor=False)

    # Default to highest-risk row so user immediately sees meaningful risk reduction
    probs_all = risk_model.predict_proba(df[REQUIRED_FEATURES])[:, 1]
    default_idx = int(probs_all.argmax())

    c_sel, c_reset = st.columns([4, 1], vertical_alignment="bottom")
    with c_sel:
        row_idx = st.number_input(
            "Select observation index",
            min_value=0,
            max_value=len(df) - 1,
            value=default_idx,
            step=1,
            key="sim_row_input",
        )
    with c_reset:
        if st.button("Reset sliders", icon=":material/restart_alt:", width="stretch"):
            for feat in CONTROLLABLE_FEATURES:
                st.session_state[f"slider_{feat}"] = float(df.loc[int(row_idx), feat])
            st.rerun()

    base_row = df.loc[int(row_idx)]

    col_ctrl, col_res = st.columns([2, 3])
    changes: dict[str, float] = {}
    with col_ctrl:
        with st.container(border=True):
            st.markdown("**Adjust controllable parameters**")
            for feat in CONTROLLABLE_FEATURES:
                low, high = FEATURE_BOUNDS[feat]
                step = 0.01 if feat == "ToolWear" else 0.5
                unit = FEATURE_UNITS.get(feat, "")
                val = st.slider(
                    f"{feat} ({unit})",
                    min_value=float(low),
                    max_value=float(high),
                    value=float(base_row[feat]),
                    step=float(step),
                    key=f"slider_{feat}",
                )
                changes[feat] = float(val)

    sim_res = simulate_intervention(
        row=base_row,
        changes=changes,
        risk_model=risk_model,
        causal_effects=causal_effects,
    )

    with col_res:
        with st.container(border=True):
            st.markdown("**Simulated outcome**")
            s1, s2, s3 = st.columns(3)
            with s1:
                st.metric("Baseline risk", f"{sim_res['baseline_prob'] * 100:.1f}%")
            with s2:
                st.metric(
                    "Simulated risk (RF)",
                    f"{sim_res['new_prob'] * 100:.1f}%",
                    delta=f"{sim_res['abs_change'] * 100:+.1f} pp",
                    delta_color="inverse",
                )
            with s3:
                c_adj = sim_res["causal_adjusted_prob"]
                st.metric(
                    "DoWhy linear projection",
                    f"{c_adj * 100:.1f}%" if c_adj is not None else "No change",
                )

            bar_labels = ["Baseline", "Simulated (RF)"]
            bar_vals = [sim_res["baseline_prob"] * 100, sim_res["new_prob"] * 100]
            bar_colors = [PALETTE["navy"], PALETTE["teal"] if sim_res["abs_change"] <= 0 else PALETTE["coral"]]
            if sim_res["causal_adjusted_prob"] is not None:
                bar_labels.append("DoWhy Linear Est.")
                bar_vals.append(sim_res["causal_adjusted_prob"] * 100)
                bar_colors.append(PALETTE["mustard"])

            fig_sim = go.Figure(
                go.Bar(x=bar_labels, y=bar_vals, marker_color=bar_colors, text=[f"{v:.1f}%" for v in bar_vals], textposition="auto")
            )
            fig_sim.update_layout(
                title="Estimated failure probability: baseline vs. intervention",
                yaxis_title="Failure probability (%)",
                yaxis_range=[0, 105],
                template="plotly_white",
                height=320,
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
            )
            st.plotly_chart(fig_sim, width="stretch", alt="Bar chart comparing baseline and simulated failure probabilities.")

# ---------------------------------------------------------------------------
# VIEW 4: RECOMMENDATIONS & VALIDATION
# ---------------------------------------------------------------------------
elif view == "Recommendations & Validation":
    st.subheader(f"Minimal interventions & causal validation {source_badge}", anchor=False)

    probs_all = risk_model.predict_proba(df[REQUIRED_FEATURES])[:, 1]
    high_risk_idx = int(probs_all.argmax())
    target_row = df.loc[high_risk_idx]

    step_pct = st.select_slider("Candidate adjustment step", options=[0.05, 0.10, 0.15, 0.20], value=0.10)
    recs = recommend_interventions(
        row=target_row,
        risk_model=risk_model,
        causal_effects=causal_effects,
        step_pct=float(step_pct),
    )

    with st.container(border=True):
        st.markdown(f"**Top recommended actions for highest-risk observation (row {high_risk_idx}, baseline risk {probs_all[high_risk_idx] * 100:.1f}%)**")
        for idx, rec in enumerate(recs[:3], start=1):
            badge_color = "green" if rec["confidence"] == "High" else ("orange" if rec["confidence"] == "Medium" else "red")
            st.markdown(f"{idx}. :{badge_color}[{rec['confidence']} confidence] — {rec['summary']}")

    with st.container(border=True):
        st.markdown("**DoWhy causal effect estimates & refutation checks**")
        st.caption("All values are estimated effects per +1 unit increase in treatment, conditional on the assumed DAG.")
        eff_df = pd.DataFrame(causal_effects)
        display_cols = [
            "treatment",
            "estimated_effect",
            "ci_low",
            "ci_high",
            "p_value",
            "refutation_new_effect",
            "robust",
            "confidence",
        ]
        avail_cols = [c for c in display_cols if c in eff_df.columns]
        st.dataframe(eff_df[avail_cols], width="stretch", alt="Table of DoWhy estimated causal effects, confidence intervals, and refutation results.")

    col_econ, col_eval = st.columns(2)
    with col_econ:
        with st.container(border=True):
            st.markdown("**EconML LinearDML heterogeneous effect (CATE)**")
            if econml_cate.get("status") == "ok":
                st.metric("Mean CATE (Temperature -> Failure)", f"{econml_cate['mean_cate']:.5f}")
                st.caption(
                    f"Range across ToolWear: [{econml_cate['min_cate']:.5f}, {econml_cate['max_cate']:.5f}] | "
                    f"95% CI: [{econml_cate['mean_ci_low']:.5f}, {econml_cate['mean_ci_high']:.5f}]"
                )
            else:
                st.warning(f"EconML estimation unavailable: {econml_cate.get('error')}", title="EconML warning")

    with col_eval:
        with st.container(border=True):
            st.markdown("**Automated evaluation metrics**")
            if is_synthetic:
                eff_acc = evaluate_effect_accuracy(df, risk_bundle, causal_effects)
                int_eval = evaluate_intervention_success(risk_bundle["X_test"], risk_model, causal_effects, n_samples=25)
                st.metric("Risk probability MSE (vs. true DGP)", f"{eff_acc['risk_prob_mse']:.5f}")
                st.metric("Intervention success rate (held-out)", f"{int_eval['success_rate'] * 100:.1f}%")
                if eff_acc["temperature_ate_abs_error"] is not None:
                    st.caption(
                        f"True Temp ATE (+1K): {eff_acc['true_temperature_ate_per_1k']:.5f} | "
                        f"DoWhy Est.: {eff_acc['estimated_temperature_ate_per_1k']:.5f} | "
                        f"Abs Error: {eff_acc['temperature_ate_abs_error']:.5f}"
                    )
            else:
                st.info("Ground-truth DGP metrics are shown only for synthetic datasets.", title="Uploaded dataset")

# ---------------------------------------------------------------------------
# VIEW 5: DATA VIEW
# ---------------------------------------------------------------------------
else:
    st.subheader(f"Dataset ingestion & summary {source_badge}", anchor=False)
    d1, d2, d3 = st.columns(3)
    with d1:
        st.metric("Rows", f"{data_report['n_rows']}")
    with d2:
        st.metric("Missing values imputed", f"{data_report['missing_imputed']}")
    with d3:
        st.metric("Failure events", f"{int(df[TARGET_COLUMN].sum())}")

    with st.container(border=True):
        st.markdown("**Data preview (first 50 rows)**")
        st.dataframe(df.head(50), width="stretch", alt="Preview table of preprocessed industrial sensor data.")

    with st.container(border=True):
        st.markdown("**Summary statistics**")
        st.dataframe(df[REQUIRED_FEATURES + [TARGET_COLUMN]].describe().T, width="stretch", alt="Summary statistics table for sensor features and failure outcome.")

