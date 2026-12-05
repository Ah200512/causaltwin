# CausalTwin

Prototype causal digital twin for industrial failure-risk modeling, counterfactual "what-if" simulation, and minimal-cost intervention recommendation.

## Architecture

- **`src/data.py`**: Synthetic industrial sensor time-series generator (`MachineLoad`, `Pressure`, `ToolWear`, `Temperature`, `Vibration`, `Failure`, clearly flagged `is_synthetic=True`) and CSV ingestion/validation/interpolation pipeline.
- **`src/causal_graph.py`**: Ground-truth industrial DAG, Tigramite `PCMCI` time-series causal discovery, and structural accuracy evaluation (Precision, Recall, F1, Structural Hamming Distance).
- **`src/modeling.py`**: `RandomForestClassifier` baseline failure-risk model, `DoWhy` causal effect estimation (`identify_effect`, `estimate_effect`, `random_common_cause` refutation), `EconML` `LinearDML` CATE estimation, and holdout effect accuracy checks.
- **`src/intervention.py`**: Counterfactual `simulate_intervention()` function, minimal-cost `recommend_interventions()` ranker, and `evaluate_intervention_success()` validation.
- **`app.py`**: Streamlit UI with neutral gray (`#F5F5F5`) light theme and Coral (`#FF6F61`), Teal (`#06D6A0`), and Mustard (`#FFC107`) accents.

## Setup

```powershell
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Or with standard `pip`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Launch App

```powershell
.venv\Scripts\streamlit.exe run app.py
```

## Demo Walkthrough

1. Launch the app (`Synthetic sample` is selected by default and labeled `(simulated data)`).
2. **Risk Dashboard**: Inspect overall failure rate, RandomForest accuracy/ROC-AUC, sensor time series, and correlational feature importances.
3. **Causal Graph**: Compare the `Ground-Truth DAG` and `PCMCI Discovered DAG`, inspect Precision/Recall/SHD, and review lagged causal links.
4. **What-If Simulator**: Select the highest-risk observation, lower `Temperature` or `ToolWear` using the sliders, and observe both the surrogate RF risk reduction and the DoWhy linear causal projection.
5. **Recommendations & Validation**: Review top minimal-cost interventions (`"Estimated effect: ..."` with confidence levels), DoWhy refutation results, EconML CATE intervals, and held-out intervention success rate.

## Assumptions & Limitations

All causal estimates assume **unconfoundedness** (no unobserved confounders given the selected DAG), **faithfulness**, **stationarity** (for PCMCI), and **acyclicity**. Outputs are presented as *estimated effects* conditional on these assumptions.

