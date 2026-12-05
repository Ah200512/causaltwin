"""Predictive failure-risk modeling, DoWhy causal effect estimation, and EconML CATE."""

from __future__ import annotations

import warnings
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import CausalModel
from econml.dml import LinearDML
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split

from src.causal_graph import graph_to_dot
from src.data import (
    CONTROLLABLE_FEATURES,
    REQUIRED_FEATURES,
    TARGET_COLUMN,
    compute_true_failure_probability,
)


def train_failure_risk_model(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET_COLUMN,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a RandomForestClassifier baseline to predict failure probability."""
    feat_cols = features if features is not None else REQUIRED_FEATURES
    X = df[feat_cols].copy()
    y = df[target].astype(int)

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1] if len(clf.classes_) > 1 else np.zeros(len(X_test))

    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, y_prob)) if y_test.nunique() > 1 else float("nan")

    importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(feat_cols, clf.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    return {
        "model": clf,
        "features": feat_cols,
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
        "feature_importances": importances,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob_test": y_prob,
    }


def _extract_ci_and_pvalue(estimate: Any, treatment: str) -> tuple[float | None, float | None, float | None]:
    """Safely extract analytical OLS confidence interval and p-value from a DoWhy CausalEstimate."""
    ci_low, ci_high, p_val = None, None, None
    try:
        ols_model = getattr(getattr(estimate, "estimator", None), "model", None)
        if ols_model is not None and hasattr(ols_model, "conf_int") and hasattr(ols_model, "pvalues"):
            conf = ols_model.conf_int()
            pvals = ols_model.pvalues
            # statsmodels returns DataFrame/Series or ndarray; treatment is typically index 1 (after const)
            if hasattr(conf, "loc") and treatment in conf.index:
                ci_low = float(conf.loc[treatment, 0])
                ci_high = float(conf.loc[treatment, 1])
                p_val = float(pvals.loc[treatment])
                return ci_low, ci_high, p_val
            conf_arr = np.asarray(conf, dtype=float)
            pvals_arr = np.asarray(pvals, dtype=float)
            if conf_arr.shape[0] > 1:
                ci_low = float(conf_arr[1, 0])
                ci_high = float(conf_arr[1, 1])
                p_val = float(pvals_arr[1])
                return ci_low, ci_high, p_val
    except Exception:
        pass

    return ci_low, ci_high, p_val


def estimate_causal_effects(
    df: pd.DataFrame,
    graph: nx.DiGraph,
    treatments: list[str] | None = None,
    outcome: str = TARGET_COLUMN,
) -> list[dict[str, Any]]:
    """Run DoWhy model -> identify -> estimate -> refute for each candidate treatment.

    Assumptions:
      - Unconfoundedness (no unobserved confounders given the assumed DAG)
      - Positivity and SUTVA
    """
    cand_treatments = treatments if treatments is not None else CONTROLLABLE_FEATURES
    dot_str = graph_to_dot(graph)
    results: list[dict[str, Any]] = []

    for treatment in cand_treatments:
        if treatment not in graph.nodes() or outcome not in graph.nodes():
            results.append(
                {
                    "treatment": treatment,
                    "status": "error",
                    "error": f"'{treatment}' or '{outcome}' missing from causal graph.",
                    "confidence": "Low",
                }
            )
            continue

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = CausalModel(
                    data=df,
                    treatment=treatment,
                    outcome=outcome,
                    graph=dot_str,
                )
                identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
                estimate = model.estimate_effect(
                    identified_estimand,
                    method_name="backdoor.linear_regression",
                    confidence_intervals=False,
                    test_significance=False,
                )
                refute = model.refute_estimate(
                    identified_estimand,
                    estimate,
                    method_name="random_common_cause",
                    num_simulations=5,
                )

            effect_val = float(estimate.value)
            ci_low, ci_high, p_val = _extract_ci_and_pvalue(estimate, treatment)

            ref_new = float(getattr(refute, "new_effect", effect_val))
            ref_res = getattr(refute, "refutation_result", {}) or {}
            ref_p = ref_res.get("p_value") if isinstance(ref_res, dict) else None
            if ref_p is not None:
                ref_p = float(ref_p)

            # Robustness heuristic: random common cause should not drastically shift effect
            rel_shift = abs(ref_new - effect_val) / max(abs(effect_val), 1e-4)
            is_robust = rel_shift < 0.25 and (ref_p is None or ref_p > 0.05)

            if is_robust and p_val is not None and p_val < 0.05:
                confidence = "High"
            elif is_robust:
                confidence = "Medium"
            else:
                confidence = "Low"

            results.append(
                {
                    "treatment": treatment,
                    "status": "ok",
                    "estimated_effect": round(effect_val, 6),
                    "ci_low": round(ci_low, 6) if ci_low is not None else None,
                    "ci_high": round(ci_high, 6) if ci_high is not None else None,
                    "p_value": round(p_val, 6) if p_val is not None else None,
                    "refutation_new_effect": round(ref_new, 6),
                    "refutation_p_value": round(ref_p, 4) if ref_p is not None else None,
                    "robust": bool(is_robust),
                    "confidence": confidence,
                    "estimand_summary": str(identified_estimand).splitlines()[0],
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "treatment": treatment,
                    "status": "error",
                    "estimated_effect": None,
                    "ci_low": None,
                    "ci_high": None,
                    "p_value": None,
                    "refutation_new_effect": None,
                    "refutation_p_value": None,
                    "robust": False,
                    "confidence": "Low",
                    "estimand_summary": None,
                    "error": str(exc),
                }
            )

    return results


def estimate_econml_cate(
    df: pd.DataFrame,
    treatment: str = "Temperature",
    outcome: str = TARGET_COLUMN,
    effect_modifiers: list[str] | None = None,
    confounders: list[str] | None = None,
) -> dict[str, Any]:
    """Estimate Conditional Average Treatment Effect (CATE) using EconML LinearDML."""
    x_cols = effect_modifiers if effect_modifiers is not None else ["ToolWear"]
    w_cols = confounders if confounders is not None else [
        c for c in REQUIRED_FEATURES if c not in x_cols and c != treatment
    ]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dml = LinearDML(
                model_y=RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42),
                model_t=RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42),
                random_state=42,
            )
            Y = df[outcome].to_numpy(dtype=float)
            T = df[treatment].to_numpy(dtype=float)
            X = df[x_cols].to_numpy(dtype=float)
            W = df[w_cols].to_numpy(dtype=float) if w_cols else None

            dml.fit(Y, T, X=X, W=W)
            cate_vals = dml.effect(X)
            ci_low, ci_high = dml.effect_interval(X, alpha=0.05)

        return {
            "status": "ok",
            "treatment": treatment,
            "effect_modifiers": x_cols,
            "mean_cate": round(float(np.mean(cate_vals)), 6),
            "min_cate": round(float(np.min(cate_vals)), 6),
            "max_cate": round(float(np.max(cate_vals)), 6),
            "mean_ci_low": round(float(np.mean(ci_low)), 6),
            "mean_ci_high": round(float(np.mean(ci_high)), 6),
            "error": None,
        }
    except Exception as exc:
        return {
            "status": "error",
            "treatment": treatment,
            "error": str(exc),
        }


def evaluate_effect_accuracy(
    df: pd.DataFrame,
    risk_model_bundle: dict[str, Any],
    causal_effects: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate predicted failure-risk MSE and causal effect accuracy against true synthetic DGP."""
    X_test = risk_model_bundle["X_test"]
    y_prob_test = risk_model_bundle["y_prob_test"]

    true_probs = compute_true_failure_probability(X_test)
    prob_mse = float(mean_squared_error(true_probs, y_prob_test))

    # Compare DoWhy estimated +1K effect of Temperature vs true average +1K finite difference
    temp_plus = df.copy()
    temp_plus["Temperature"] = temp_plus["Temperature"] + 1.0
    true_temp_ate = float(
        np.mean(compute_true_failure_probability(temp_plus) - compute_true_failure_probability(df))
    )

    temp_est_row = next((r for r in causal_effects if r["treatment"] == "Temperature" and r["status"] == "ok"), None)
    est_temp_ate = temp_est_row["estimated_effect"] if temp_est_row else None
    ate_abs_error = (
        round(abs(float(est_temp_ate) - true_temp_ate), 6)
        if est_temp_ate is not None
        else None
    )

    return {
        "risk_prob_mse": round(prob_mse, 6),
        "true_temperature_ate_per_1k": round(true_temp_ate, 6),
        "estimated_temperature_ate_per_1k": est_temp_ate,
        "temperature_ate_abs_error": ate_abs_error,
    }

