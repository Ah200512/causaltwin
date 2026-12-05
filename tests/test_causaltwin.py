"""Automated pytest suite for CausalTwin core modules and Streamlit app."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.causal_graph import (
    build_ground_truth_graph,
    discover_causal_graph_pcmci,
    evaluate_graph_structure,
    graph_to_dot,
)
from src.data import (
    REQUIRED_FEATURES,
    TARGET_COLUMN,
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


def test_data_loading_and_preprocessing(tmp_path: Path) -> None:
    df_raw, meta = generate_synthetic_data(n_rows=180, seed=7, missing_rate=0.05)
    assert meta["is_synthetic"] is True
    assert meta["label"] == "synthetic"
    assert df_raw[REQUIRED_FEATURES].isna().sum().sum() > 0

    csv_path = tmp_path / "sample.csv"
    df_raw.to_csv(csv_path, index=False)

    df_clean, report = load_and_preprocess_data(csv_path, is_synthetic=True)
    assert report["n_rows"] == 180
    assert report["missing_imputed"] > 0
    assert df_clean[REQUIRED_FEATURES].isna().sum().sum() == 0
    assert set(df_clean[TARGET_COLUMN].unique()).issubset({0, 1})


def test_invalid_csv_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"WrongCol": [1, 2, 3]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_preprocess_data(bad_csv)


def test_graph_construction_and_discovery() -> None:
    truth = build_ground_truth_graph()
    dot_str = graph_to_dot(truth)
    assert "digraph {" in dot_str
    assert '"Temperature" -> "Failure";' in dot_str

    df_raw, _ = generate_synthetic_data(n_rows=300, seed=42, missing_rate=0.0)
    discovered, details = discover_causal_graph_pcmci(df_raw, tau_max=2, pc_alpha=0.05)
    assert discovered.number_of_nodes() == len(REQUIRED_FEATURES) + 1
    assert isinstance(details["lagged_edges"], list)

    metrics = evaluate_graph_structure(discovered, truth)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert metrics["shd"] >= 0


def test_effect_estimation_and_simulation() -> None:
    df_raw, _ = generate_synthetic_data(n_rows=300, seed=42, missing_rate=0.0)
    truth = build_ground_truth_graph()

    risk_bundle = train_failure_risk_model(df_raw)
    assert 0.0 <= risk_bundle["accuracy"] <= 1.0

    effects = estimate_causal_effects(df_raw, truth, treatments=["Temperature", "ToolWear"])
    assert len(effects) == 2
    assert all(e["status"] == "ok" for e in effects)
    assert all(e["confidence"] in {"High", "Medium", "Low"} for e in effects)

    cate = estimate_econml_cate(df_raw, treatment="Temperature")
    assert cate["status"] == "ok"

    eff_acc = evaluate_effect_accuracy(df_raw, risk_bundle, effects)
    assert eff_acc["risk_prob_mse"] >= 0.0

    row = df_raw.iloc[0]
    sim = simulate_intervention(
        row=row,
        changes={"Temperature": float(row["Temperature"]) - 15.0},
        risk_model=risk_bundle["model"],
        causal_effects=effects,
    )
    assert 0.0 <= sim["baseline_prob"] <= 1.0
    assert 0.0 <= sim["new_prob"] <= 1.0
    assert sim["causal_adjusted_prob"] is not None

    recs = recommend_interventions(row=row, risk_model=risk_bundle["model"], causal_effects=effects)
    assert len(recs) == len(REQUIRED_FEATURES)
    assert recs[0]["summary"].startswith("Estimated effect:")

    int_eval = evaluate_intervention_success(
        risk_bundle["X_test"],
        risk_bundle["model"],
        causal_effects=effects,
        n_samples=10,
    )
    assert int_eval["n_evaluated"] == 10
    assert 0.0 <= int_eval["success_rate"] <= 1.0

