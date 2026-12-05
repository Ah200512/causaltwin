"""Data generation and ingestion utilities for CausalTwin."""

from __future__ import annotations

from pathlib import Path
from typing import Any, IO

import numpy as np
import pandas as pd

REQUIRED_FEATURES = [
    "MachineLoad",
    "Pressure",
    "ToolWear",
    "Temperature",
    "Vibration",
]
TARGET_COLUMN = "Failure"
TIMESTAMP_COLUMN = "Timestamp"

CONTROLLABLE_FEATURES = [
    "MachineLoad",
    "Pressure",
    "ToolWear",
    "Temperature",
    "Vibration",
]

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "MachineLoad": (10.0, 100.0),
    "Pressure": (1.0, 12.0),
    "ToolWear": (0.0, 1.0),
    "Temperature": (275.0, 380.0),
    "Vibration": (0.2, 10.0),
}

FEATURE_UNITS: dict[str, str] = {
    "MachineLoad": "%",
    "Pressure": "bar",
    "ToolWear": "mm",
    "Temperature": "K",
    "Vibration": "mm/s",
}


def compute_true_failure_probability(df: pd.DataFrame) -> np.ndarray:
    """Compute the true data-generating failure probability from Temperature, Vibration, and ToolWear.

    Used only for synthetic data generation and holdout evaluation of causal/intervention accuracy.
    """
    logit = (
        -9.8
        + 0.085 * (df["Temperature"].to_numpy(dtype=float) - 305.0)
        + 1.35 * (df["Vibration"].to_numpy(dtype=float) - 3.2)
        + 3.2 * (df["ToolWear"].to_numpy(dtype=float) - 0.5)
    )
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


def generate_synthetic_data(
    n_rows: int = 600,
    seed: int = 42,
    missing_rate: float = 0.015,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a synthetic industrial sensor time-series dataset with known causal structure.

    Causal DGP (ground truth):
      - MachineLoad -> Temperature, Vibration
      - Pressure -> Temperature
      - ToolWear -> Vibration, Failure
      - Temperature -> Failure
      - Vibration -> Failure

    Returns:
        Tuple of (DataFrame, metadata dict marked with is_synthetic=True).
    """
    if n_rows < 50:
        raise ValueError("n_rows must be at least 50.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n_rows, freq="h")

    machine_load = np.zeros(n_rows)
    pressure = np.zeros(n_rows)
    tool_wear = np.zeros(n_rows)
    temperature = np.zeros(n_rows)
    vibration = np.zeros(n_rows)

    machine_load[0] = 60.0
    pressure[0] = 5.5
    tool_wear[0] = 0.1
    temperature[0] = 312.0
    vibration[0] = 3.0

    for t in range(1, n_rows):
        cycle = 8.0 * np.sin(2.0 * np.pi * t / 48.0)
        machine_load[t] = np.clip(
            0.70 * machine_load[t - 1] + 0.30 * (62.0 + cycle) + rng.normal(0.0, 6.0),
            20.0,
            98.0,
        )
        pressure[t] = np.clip(
            0.65 * pressure[t - 1] + 0.35 * 5.5 + rng.normal(0.0, 0.75),
            1.5,
            10.5,
        )
        # Gradual wear with maintenance resets when wear exceeds 0.92
        next_wear = tool_wear[t - 1] + rng.uniform(0.004, 0.014)
        if next_wear > 0.92:
            next_wear = rng.uniform(0.05, 0.12)
        tool_wear[t] = float(np.clip(next_wear, 0.0, 1.0))

        # Causal links: MachineLoad -> Temperature, Pressure -> Temperature
        target_temp = 283.0 + 0.36 * machine_load[t] + 1.9 * pressure[t]
        temperature[t] = np.clip(
            0.40 * temperature[t - 1] + 0.60 * target_temp + rng.normal(0.0, 1.8),
            278.0,
            375.0,
        )

        # Causal links: MachineLoad -> Vibration, ToolWear -> Vibration
        target_vib = 0.65 + 0.028 * machine_load[t] + 3.1 * tool_wear[t]
        vibration[t] = np.clip(
            0.35 * vibration[t - 1] + 0.65 * target_vib + rng.normal(0.0, 0.28),
            0.4,
            9.5,
        )

    df = pd.DataFrame(
        {
            TIMESTAMP_COLUMN: timestamps,
            "MachineLoad": np.round(machine_load, 3),
            "Pressure": np.round(pressure, 3),
            "ToolWear": np.round(tool_wear, 4),
            "Temperature": np.round(temperature, 3),
            "Vibration": np.round(vibration, 3),
        }
    )

    probs = compute_true_failure_probability(df)
    df[TARGET_COLUMN] = rng.binomial(1, probs).astype(int)

    # Inject small realistic missingness into sensor columns only (never target/timestamp)
    if missing_rate > 0:
        for col in REQUIRED_FEATURES:
            mask = rng.random(n_rows) < missing_rate
            df.loc[mask, col] = np.nan

    metadata = {
        "is_synthetic": True,
        "label": "synthetic",
        "n_rows": int(n_rows),
        "seed": int(seed),
        "failure_rate": float(df[TARGET_COLUMN].mean()),
    }
    return df, metadata


def load_and_preprocess_data(
    source: str | Path | IO[bytes] | IO[str],
    is_synthetic: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV dataset, validate schema, align timestamps, and impute missing values.

    Raises:
        ValueError: If CSV cannot be parsed or required columns are missing/invalid.
    """
    try:
        raw_df = pd.read_csv(source)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV data: {exc}") from exc

    if raw_df.empty:
        raise ValueError("Uploaded CSV is empty.")

    missing_cols = [c for c in REQUIRED_FEATURES + [TARGET_COLUMN] if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}. "
            f"Expected at least {REQUIRED_FEATURES + [TARGET_COLUMN]}."
        )

    df = raw_df.copy()

    # Parse and sort timestamps if present
    has_timestamp = TIMESTAMP_COLUMN in df.columns
    if has_timestamp:
        df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
        if df[TIMESTAMP_COLUMN].isna().all():
            raise ValueError(f"Column '{TIMESTAMP_COLUMN}' could not be parsed as valid timestamps.")
        df = df.dropna(subset=[TIMESTAMP_COLUMN]).sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    # Coerce numeric columns
    for col in REQUIRED_FEATURES + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = int(df[REQUIRED_FEATURES].isna().sum().sum())

    # Time-series interpolation + forward/backward fill fallback
    df[REQUIRED_FEATURES] = (
        df[REQUIRED_FEATURES]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
    )

    if df[REQUIRED_FEATURES].isna().any().any():
        raise ValueError("Dataset still contains NaN values in sensor features after imputation.")

    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0.5).astype(int)

    if len(df) < 30:
        raise ValueError("Dataset must have at least 30 valid rows after preprocessing.")

    report = {
        "is_synthetic": is_synthetic,
        "label": "synthetic" if is_synthetic else "uploaded",
        "n_rows": int(len(df)),
        "has_timestamp": has_timestamp,
        "missing_imputed": missing_before,
        "failure_rate": float(df[TARGET_COLUMN].mean()),
        "columns": list(df.columns),
    }
    return df, report


def save_sample_csv(path: str | Path = "data/sample_industrial_data.csv", n_rows: int = 600, seed: int = 42) -> Path:
    """Generate and persist the sample synthetic CSV dataset."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df, _ = generate_synthetic_data(n_rows=n_rows, seed=seed)
    df.to_csv(out_path, index=False)
    return out_path

