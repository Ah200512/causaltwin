"""What-if intervention simulator, minimal-cost recommendation engine, and validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    CONTROLLABLE_FEATURES,
    FEATURE_BOUNDS,
    REQUIRED_FEATURES,
    compute_true_failure_probability,
)


def _predict_single_prob(model: Any, row_df: pd.DataFrame) -> float:
    """Predict failure probability for a single-row DataFrame."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row_df)
        if probs.shape[1] > 1:
            return float(probs[0, 1])
        return float(probs[0, 0])
    return float(np.clip(model.predict(row_df)[0], 0.0, 1.0))


def simulate_intervention(
    row: pd.Series | dict[str, Any],
    changes: dict[str, float],
    risk_model: Any,
    features: list[str] | None = None,
    causal_effects: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Simulate a counterfactual intervention by modifying feature values in a single observation.

    Returns baseline probability, surrogate model new probability, and DoWhy linear causal estimate.
    """
    feat_cols = features if features is not None else REQUIRED_FEATURES
    base_dict = {col: float(row[col]) for col in feat_cols}
    mod_dict = dict(base_dict)

    for feat, new_val in changes.items():
        if feat in mod_dict:
            low, high = FEATURE_BOUNDS.get(feat, (-1e9, 1e9))
            mod_dict[feat] = float(np.clip(float(new_val), low, high))

    base_df = pd.DataFrame([base_dict], columns=feat_cols)
    mod_df = pd.DataFrame([mod_dict], columns=feat_cols)

    baseline_prob = _predict_single_prob(risk_model, base_df)
    new_prob = _predict_single_prob(risk_model, mod_df)
    abs_change = new_prob - baseline_prob
    rel_change_pct = (abs_change / baseline_prob * 100.0) if baseline_prob > 1e-6 else 0.0

    # Optional DoWhy linear causal effect projection
    causal_delta = None
    causal_adjusted_prob = None
    if causal_effects is not None:
        eff_map = {
            r["treatment"]: r["estimated_effect"]
            for r in causal_effects
            if r.get("status") == "ok" and r.get("estimated_effect") is not None
        }
        delta_sum = 0.0
        any_matched = False
        for feat, new_val in mod_dict.items():
            if feat in eff_map and abs(new_val - base_dict[feat]) > 1e-9:
                delta_sum += float(eff_map[feat]) * (new_val - base_dict[feat])
                any_matched = True
        if any_matched:
            causal_delta = round(delta_sum, 6)
            causal_adjusted_prob = round(float(np.clip(baseline_prob + delta_sum, 0.0, 1.0)), 4)

    return {
        "baseline_prob": round(baseline_prob, 4),
        "new_prob": round(new_prob, 4),
        "abs_change": round(abs_change, 4),
        "rel_change_pct": round(rel_change_pct, 2),
        "causal_delta_estimate": causal_delta,
        "causal_adjusted_prob": causal_adjusted_prob,
        "baseline_row": base_dict,
        "modified_row": mod_dict,
    }


def recommend_interventions(
    row: pd.Series | dict[str, Any],
    risk_model: Any,
    causal_effects: list[dict[str, Any]] | None = None,
    features: list[str] | None = None,
    step_pct: float = 0.10,
    costs: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate single-feature adjustments (+-step_pct) and rank by risk reduction per unit cost."""
    cand_features = features if features is not None else CONTROLLABLE_FEATURES
    cost_map = costs if costs is not None else {f: 1.0 for f in cand_features}
    eff_lookup = {r["treatment"]: r for r in (causal_effects or [])}

    recommendations: list[dict[str, Any]] = []
    for feat in cand_features:
        current_val = float(row[feat])
        best_dir_rec: dict[str, Any] | None = None

        for direction in (-1.0, 1.0):
            delta = current_val * step_pct * direction
            # Handle zero-valued features (e.g., ToolWear near 0)
            if abs(delta) < 1e-6:
                low, high = FEATURE_BOUNDS.get(feat, (0.0, 1.0))
                delta = (high - low) * step_pct * direction

            target_val = current_val + delta
            sim = simulate_intervention(
                row=row,
                changes={feat: target_val},
                risk_model=risk_model,
                causal_effects=causal_effects,
            )
            risk_drop = sim["baseline_prob"] - sim["new_prob"]
            unit_cost = max(float(cost_map.get(feat, 1.0)), 1e-6)
            score = risk_drop / unit_cost

            if best_dir_rec is None or score > best_dir_rec["score"]:
                eff_info = eff_lookup.get(feat, {})
                conf = eff_info.get("confidence", "Medium")
                action_verb = "Reduce" if direction < 0 else "Increase"
                pct_label = int(round(step_pct * 100))
                rel_drop_pct = (
                    (risk_drop / sim["baseline_prob"] * 100.0)
                    if sim["baseline_prob"] > 1e-6
                    else 0.0
                )

                best_dir_rec = {
                    "feature": feat,
                    "direction": "decrease" if direction < 0 else "increase",
                    "action_verb": action_verb,
                    "step_pct": pct_label,
                    "current_value": round(current_val, 3),
                    "recommended_value": round(sim["modified_row"][feat], 3),
                    "baseline_prob": sim["baseline_prob"],
                    "new_prob": sim["new_prob"],
                    "risk_reduction": round(risk_drop, 4),
                    "rel_reduction_pct": round(rel_drop_pct, 1),
                    "cost": unit_cost,
                    "score": round(score, 4),
                    "confidence": conf,
                    "causal_effect": eff_info.get("estimated_effect"),
                    "summary": (
                        f"Estimated effect: {action_verb} {feat} by {pct_label}% "
                        f"({current_val:.2f} -> {sim['modified_row'][feat]:.2f}) -> "
                        f"predicted risk drops by {rel_drop_pct:.1f}% "
                        f"(confidence: {conf})"
                    ),
                }

        if best_dir_rec is not None:
            recommendations.append(best_dir_rec)

    recommendations.sort(key=lambda r: r["score"], reverse=True)
    return recommendations


def evaluate_intervention_success(
    df_test: pd.DataFrame,
    risk_model: Any,
    causal_effects: list[dict[str, Any]] | None = None,
    n_samples: int = 30,
    step_pct: float = 0.10,
) -> dict[str, Any]:
    """Apply top recommended intervention on test rows and check if true DGP risk drops."""
    sample_df = df_test.head(min(n_samples, len(df_test))).copy()
    if sample_df.empty:
        return {"n_evaluated": 0, "success_rate": 0.0, "mean_true_risk_drop": 0.0}

    successes = 0
    true_drops: list[float] = []

    for _, row in sample_df.iterrows():
        recs = recommend_interventions(
            row=row,
            risk_model=risk_model,
            causal_effects=causal_effects,
            step_pct=step_pct,
        )
        if not recs:
            continue
        top = recs[0]
        before_df = pd.DataFrame([row[REQUIRED_FEATURES].to_dict()])
        after_dict = row[REQUIRED_FEATURES].to_dict()
        after_dict[top["feature"]] = top["recommended_value"]
        after_df = pd.DataFrame([after_dict])

        p_before = float(compute_true_failure_probability(before_df)[0])
        p_after = float(compute_true_failure_probability(after_df)[0])
        drop = p_before - p_after
        true_drops.append(drop)
        if drop > 0:
            successes += 1

    n_eval = len(true_drops)
    return {
        "n_evaluated": n_eval,
        "success_rate": round(successes / n_eval, 4) if n_eval > 0 else 0.0,
        "mean_true_risk_drop": round(float(np.mean(true_drops)), 5) if n_eval > 0 else 0.0,
    }

