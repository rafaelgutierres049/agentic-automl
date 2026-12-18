# AgenticML

**English** | [Português](README.pt-BR.md)

> Explainable AutoML: six LLM agents orchestrated with LangGraph take a tabular dataset and a natural-language request and return a trained model, predictions, and a written report. Benchmarked against FLAML (isolated holdout, 10 seeds), predictive performance is statistically equivalent. What AgenticML adds is explainability: every pipeline decision comes with a natural-language justification.

**MBA thesis (TCC) — Data Science and Analytics**
Author: Rafael Ponte Gutierres

> **Language note:** AgenticML was built for Brazilian Portuguese users. By design, all reports, alerts, and justifications it generates are in Portuguese. The code and this README are in English.

---

## Overview

The user uploads a file (CSV/Excel) and a sentence such as *"Predict whether the customer will cancel the contract"*. AgenticML then:

1. inspects the data and diagnoses quality issues,
2. decides on feature transformations, **applies** them, and justifies each one,
3. infers the problem type from the prompt and the data,
4. compares candidate algorithms with cross-validation and trains the best one,
5. generates predictions and a report in two versions: **technical** and **plain-language**.

The LLM plans and explains. All the numerical work (issue detection, transformations, training, metrics) runs as deterministic code (pandas/scikit-learn/XGBoost), so the experiments are reproducible.

---

## Architecture

### LangGraph flow

```mermaid
flowchart TD
    IN([Dataset + prompt]) --> A1
    A1[1 · Ingestion & Inspection] --> A2
    A2[2 · Data Quality Diagnosis] --> A3
    A3[3 · Feature Engineering] --> A4
    A4[4 · Natural-Language Interpretation] --> A5
    A5[5 · Model Selection & Training] --> A6
    A6[6 · Prediction & Explanation] --> OUT([.joblib model + report + predictions])

    A1 -. critical error .-> E6
    A2 -. high severity .-> E6
    A3 -. error .-> E6
    A4 -. type not identified .-> E6
    E6[6 · Error mode] --> ERR([Explained error message])
```

- All agents share a single `AgenticMLState` ([core/state.py](core/state.py)). Each agent reads what the earlier agents produced and adds its own output.
- After agents 1 to 4, a conditional router ([core/graph.py](core/graph.py)) checks `status == "error"`. On error, the flow skips straight to Agent 6 in **error mode** (short-circuit, spec §7.2). Agent 5 reports failure through the same `status`, and Agent 6 handles it.
- The LLM is selected with `PRIMARY_LLM` (GPT-4o or Claude Sonnet) and runs at `temperature=0.0` ([core/llm.py](core/llm.py)).

### The 6 agents

| # | Agent | What it does | LLM role | Short-circuits when |
|---|-------|--------------|----------|---------------------|
| 1 | **Ingestion & Inspection** ([agent1](agents/agent1_ingestion.py)) | Reads the file and detects encoding, types, distributions, and missing values; sanitizes cell content | None (programmatic) | File is empty, corrupted, or unreadable; dataset has a single column |
| 2 | **Data Quality Diagnosis** ([agent2](agents/agent2_quality.py)) | Deterministic detectors: `missing_values`, `class_imbalance`, `high_correlation`, `duplicate_rows`, `constant_columns`, `overfitting_risk` | Writes the alerts and flags semantic risks (leakage suggested by column names, bias in demographic variables) | Any issue has `high` severity |
| 3 | **Feature Engineering** ([agent3](agents/agent3_features.py)) | Applies imputation, encoding (label/one-hot), and scaling with scikit-learn; stores `fitted_params` so new data can be transformed the same way | Plans the transformations and justifies each one | An execution error occurs |
| 4 | **Natural-Language Interpretation** ([agent4](agents/agent4_interpretation.py)) | Infers the problem type: classification, regression, clustering, time series, or anomaly detection | Classifies the user's request with a justification; sets `diverged_from_user` if it disagrees with the user's hint | Prompt is too vague or confidence is too low |
| 5 | **Model Selection & Training** ([agent5](agents/agent5_training.py)) | Compares candidates (e.g. Logistic Regression, Random Forest, XGBoost, SVM) with 5-fold CV and a light `RandomizedSearchCV` (10 iterations per candidate); trains the winner | None (fully programmatic) | No candidate meets the minimum (F1 < 0.30 or R² < 0) |
| 6 | **Prediction & Explanation** ([agent6](agents/agent6_explanation.py)) | Generates predictions (JSON/CSV), feature importances, and the final report; validates the schema of prediction data | Writes the technical and plain-language explanations, citing the decisions of every earlier agent | Prediction data schema differs from the training schema |

**Security:** cell contents are never sent to the LLM, only column names, types, and aggregate statistics. This prevents prompt injection through the dataset and keeps the data from leaking.

**Fallback mode:** without an API key, every agent has a deterministic path (type heuristics in Agent 3, keyword matching in Agent 4, templates in Agent 6). The whole system runs end to end without an LLM.

---

## Benchmark: AgenticML vs FLAML

### Protocol

| Item | Setting |
|------|---------|
| Datasets | Iris (multiclass), Titanic (binary), California Housing (regression, 1,000-row sample) |
| Metric | Weighted F1 (classification), R² (regression) |
| Split | Isolated 80/20 stratified holdout; **the same split** for both systems ([`flaml_splits/`](notebooks/experiments/flaml_splits/)) |
| Repetitions | 10 seeds (0–9) per dataset |
| FLAML | `time_budget = 240 s` per run |
| AgenticML | GPT-4o, `temperature = 0.0` |
| Statistical test | Paired Wilcoxon + paired t-test over the 10 seeds |

The reported metric is always the holdout score, never the CV score used to select the model.

### Results (mean ± standard deviation, n = 10)

| Dataset | Metric | AgenticML | FLAML | Δ (AgenticML − FLAML) | Wilcoxon *p* | Paired t *p* |
|---------|--------|-----------|-------|-----------------------|--------------|--------------|
| Iris | Weighted F1 | 0.9599 ± 0.0410 | 0.9599 ± 0.0212 | +0.0000 | 0.711 | 0.999 |
| Titanic | Weighted F1 | 0.8305 ± 0.0268 | 0.8304 ± 0.0185 | +0.0001 | 0.922 | 0.989 |
| California Housing | R² | 0.7554 ± 0.0250 | 0.7602 ± 0.0322 | −0.0048 | 0.432 | 0.332 |

Mean RMSE on California Housing: AgenticML 0.574 · FLAML 0.568.

**None of the differences is statistically significant.** On all three datasets AgenticML matches FLAML's predictive performance. Its variance across seeds is somewhat higher on Iris and Titanic.

![AgenticML vs FLAML — mean and 95% CI](notebooks/experiments/comparacao_multiseed.png)

![Per-seed spread](notebooks/experiments/dispersao_multiseed.png)

*(Chart labels are in Portuguese.)*

### Execution time

| Dataset | AgenticML (full pipeline) | FLAML (configured `time_budget`) |
|---------|---------------------------|----------------------------------|
| Iris | 15.9 ± 2.7 s | 240 s |
| Titanic | 27.4 ± 16.0 s | 240 s |
| California Housing | 16.2 ± 1.6 s | 240 s |

AgenticML's time includes the LLM calls and report generation. FLAML's 240 s is **a configuration choice**, not the time it needs: FLAML always uses its full `time_budget`. In exploratory tests with smaller budgets, close to AgenticML's runtime, FLAML reached similar performance. **Execution time therefore does not distinguish the two systems.** What AgenticML adds is explainability, not speed.

### Models selected

| Dataset | AgenticML | FLAML |
|---------|-----------|-------|
| Iris | SVM (5), Logistic Regression (4), XGBoost (1) | `lrl1` (6), `rf` (2), `extra_tree` (1), `xgboost` (1) |
| Titanic | XGBoost (6), Random Forest (3), SVM (1) | `lgbm` (5), `xgboost` (4), `xgb_limitdepth` (1) |
| California Housing | XGBoost (10) | `lgbm` (7), `xgboost` (3) |

### AgenticML optimism gap (CV − holdout)

| Dataset | CV score (selection) | Mean gap |
|---------|----------------------|----------|
| Iris | 0.9749 | +0.015 |
| Titanic | 0.8258 | −0.005 |
| California Housing | 0.7263 | −0.029 |

A gap close to zero shows that the CV score used for model selection does not overstate real performance.

### Methodological notes

- An initial exploratory analysis (one run per dataset, no isolated holdout) suggested AgenticML had an advantage. That advantage **did not hold up** under the protocol above and was discarded. The figures in this section are the only valid ones.
- The spec named **Auto-sklearn** as the baseline. Auto-sklearn only runs on Linux, so it was replaced by **FLAML**, an established cross-platform AutoML library.
- Raw results are in [`agenticml_multiseed_results.csv`](notebooks/experiments/agenticml_multiseed_results.csv) and [`flaml_multiseed_results.csv`](notebooks/experiments/flaml_multiseed_results.csv). The evaluation harness is [`tcc_eval.py`](notebooks/experiments/tcc_eval.py).

### Conclusion

AgenticML matches a conventional AutoML tool on predictive performance. Its value lies elsewhere: the user describes the problem in natural language, every pipeline decision (diagnosis, transformations, model choice) comes with a justification, and the final report is written at two levels, technical and plain-language.

---

## Stack

- **Python 3.11**
- **LangGraph + LangChain**: agent orchestration
- **GPT-4o (OpenAI) / Claude Sonnet (Anthropic)**: LLMs
- **FastAPI**: REST API
- **pandas, scikit-learn, XGBoost, imbalanced-learn**: data processing and training
- **FLAML, SciPy**: baseline and statistical tests (thesis evaluation)

---

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS:** XGBoost requires `brew install libomp`.

Set your API keys in `.env` (copy it from `.env.example`):

```bash
cp .env.example .env
# Edit .env with your keys
```

---

## Usage

### REST API

```bash
uvicorn main:app --reload
```

**POST /api/v1/analyze**: runs the full pipeline.
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "dataset=@my_dataset.csv" \
  -F "prompt=Prever se o cliente vai cancelar o contrato"
```

**POST /api/v1/predict**: generates predictions with a trained model.
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "prediction_data=@new_data.csv" \
  -F "pipeline_artifact=@pipeline.joblib"
```

The `pipeline_artifact_url` field in the `/analyze` response points to `GET /api/v1/artifact/{token}`, which returns the `.joblib` file as a download. Save it and send it to `/predict`.

### Notebooks (thesis)

```bash
jupyter lab
```

Open the notebooks in `notebooks/experiments/`:

| Notebook | Contents |
|----------|----------|
| `01_iris_classification.ipynb` | Iris: multiclass classification |
| `02_titanic_classification.ipynb` | Titanic: binary classification |
| `03_california_housing_regression.ipynb` | California Housing: regression |
| `05_comparacao_final_tcc.ipynb` | Multi-seed benchmark against FLAML and statistical tests |

---

## Project structure

```
agenticml/
├── agents/            # The 6 agents (agent1_ingestion.py … agent6_explanation.py)
├── core/              # State, LangGraph graph, config, and LLM factory
├── api/routes/        # /analyze and /predict endpoints
├── notebooks/experiments/  # Experiments, benchmark, and thesis results
├── main.py            # FastAPI entry point
└── agenticml_spec.md  # System specification (source of truth, in Portuguese)
```

---

## Spec

The full specification is in [`agenticml_spec.md`](agenticml_spec.md) (in Portuguese).
Whenever an instruction conflicts with the spec, **the spec wins**.
