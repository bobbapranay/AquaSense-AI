# AquaSense AI

AquaSense AI is an end-to-end water quality analysis project for the VOIS AICTE Batch 2 (2026–2027) programme. Phases 1–8 are implemented locally: project scaffolding, dataset validation and EDA, leakage-safe preprocessing, baseline classifier training, held-out evaluation, a reusable prediction backend, a Streamlit application, and release documentation. Streamlit Community Cloud deployment has not been performed.

## Problem statement

Water quality is assessed using measurements such as pH, dissolved solids, and other physical or chemical indicators. Interpreting these measurements consistently can be challenging. This project explores how a labeled dataset and machine-learning workflow can support educational water-quality analysis. Predictions are model estimates, not a substitute for laboratory testing or regulatory guidance.

## Project objectives

- Establish a clear, modular Python project structure.
- Integrate and document a suitable water quality dataset.
- Explore the data and prepare reproducible training and evaluation workflows.
- Compare appropriate machine-learning approaches using transparent metrics.
- Present contextualized analytical results through a Streamlit interface.

## Key features

- Validated source dataset, exploratory analysis, and train-only preprocessing.
- Reproducible Logistic Regression, Decision Tree, and Random Forest pipelines.
- Held-out evaluation, confusion matrices, comparison results, and feature interpretation.
- Persisted Random Forest pipeline with validated single-sample and batch prediction.
- Streamlit dashboard, CSV prediction/download, reusable dataset visualizations, and session-only history.
- Input validation and explicit water-safety limitations throughout the app.

## Technology stack

- Python
- Pandas and NumPy for data handling
- Matplotlib and Seaborn for visualization
- Scikit-learn for machine-learning workflows and evaluation
- Jupyter and ipykernel for exploratory analysis
- Joblib for the fitted model artifact
- Streamlit for the dashboard and prediction interface
- Pytest for automated tests

## Dataset

The supplied `data/water_potability.csv` contains 3,276 rows and 10 columns: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`, and `Potability`. The target has 1,998 non-potable (`0`) and 1,278 potable (`1`) rows. Missing measurements occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162); no duplicate rows were found. Dataset provenance, license, measurement units, and label definition still need confirmation. The original CSV is preserved.

The Phase 2 exploratory analysis is in [`notebooks/water_quality_analysis.ipynb`](notebooks/water_quality_analysis.ipynb). It uses the reusable loader and visualization helpers in `src/`, reports data quality and distributions, and saves figures under `figures/`. Missing values and potential outliers are investigated but not modified or removed. No imputer is fitted and no model is trained.

## Phase 3: Preprocessing and feature analysis

The preprocessing workflow is documented and executed in [`notebooks/data_preprocessing.ipynb`](notebooks/data_preprocessing.ipynb), with reusable functions in [`src/preprocessing.py`](src/preprocessing.py) and [`src/feature_analysis.py`](src/feature_analysis.py).

- Split features and `Potability` into training/testing sets using an 80/20 split, `random_state=42`, and stratification. The dataset produced 2,620 training rows and 656 test rows, with all nine input features and both classes in each split.
- Fit median imputers on training features only; use the fitted pipelines to transform their corresponding test features. This keeps test information out of imputation statistics.
- Use `StandardScaler` after imputation for Logistic Regression preprocessing. Decision Tree and Random Forest preprocessing use median imputation without scaling.
- Summarize feature means, medians, standard deviations, ranges, correlations, and target-group mean differences. No feature pair met the high-correlation screening threshold of |r| ≥ 0.90 in this dataset. Correlation is descriptive, not causal evidence or model-based feature importance.
- Save Phase 3 feature-distribution, correlation, and target-comparison charts under `reports/figures/`. The existing Phase 2 EDA charts remain under `figures/`.

No classifier is trained, no prediction is generated, and no model evaluation or tuning is performed in this phase.

## Phase 4: Model development

The reusable training implementation is in [`src/model_training.py`](src/model_training.py), with the sequential training walkthrough in [`notebooks/model_development.ipynb`](notebooks/model_development.ipynb).

- **Logistic Regression:** median imputation, `StandardScaler`, `max_iter=1000`, `random_state=42`.
- **Decision Tree:** median imputation without scaling; fixed baseline `max_depth=8`, `min_samples_leaf=2`, `random_state=42`.
- **Random Forest:** median imputation without scaling; 100 estimators and `random_state=42`.

Each estimator is part of a complete scikit-learn `Pipeline` using the Phase 3 preprocessing configuration. `train_all_models` loads and validates the data, creates the existing stratified 80/20 split (`random_state=42`), and fits all three pipelines using only `X_train` and `y_train`. It returns fitted pipelines and retains the untouched test partition for evaluation. Phase 4 itself does not tune or select models.

## Phase 5: Model evaluation and interpretation

The reusable evaluation functions are in [`src/model_evaluation.py`](src/model_evaluation.py), with the sequential walkthrough in [`notebooks/model_evaluation.ipynb`](notebooks/model_evaluation.ipynb). The Phase 4 workflow is rerun on the same stratified split; all three fitted pipelines are evaluated against the same 656 held-out rows. The test partition is used only for predictions and evaluation, never for fitting or preprocessing.

The positive class is potable water (`Potability = 1`). Precision, recall, and F1 use that positive class and `zero_division=0`. On this fixed test split:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 |
| Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 |
| Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 |

Random Forest has the highest accuracy, precision, recall, and F1-score on this split. It is the selected candidate under the documented primary criterion of highest test F1-score. Its recall is still low, and precision (0.645) is substantially higher than recall (0.305); this is only the best measured trade-off among these three baselines, not a satisfactory or safety-certified operating point. Logistic Regression predicts every test sample as non-potable at its default decision threshold: TN=400, FP=0, FN=256, TP=0. Decision Tree has TN=349, FP=51, FN=189, TP=67; Random Forest has TN=357, FP=43, FN=178, TP=78. Thus, models differ in their error patterns, and the false-positive/false-negative trade-off remains important.

Tree impurity-based importance ranks `ph`, `Chloramines`, and `Sulfate` highest for the Decision Tree; for Random Forest, `ph`, `Sulfate`, and `Hardness` rank highest. Logistic Regression's largest absolute standardized coefficient is for `Solids` (+0.0604), followed by `Chloramines` (+0.0423); these coefficients describe fitted log-odds changes per standardized feature unit and are not directly comparable to tree importance. None of these measures establishes causation.

The comparison CSV is [`reports/model_comparison.csv`](reports/model_comparison.csv). Comparison, three confusion-matrix, two tree-importance, and Logistic Regression coefficient charts are saved in [`reports/figures/`](reports/figures/). Dataset provenance, sampling context, units, and target-label definition remain unconfirmed. Results come from one held-out split and cannot establish drinking-water safety; laboratory testing and applicable regulatory guidance are necessary. No tuning was performed.

## Phase 6: Prediction engine and backend

The reusable prediction API is in [`src/prediction.py`](src/prediction.py). It saves and loads the complete Phase 4 Random Forest pipeline, including its median imputer, from [`models/aquasense_random_forest.joblib`](models/aquasense_random_forest.joblib); training metadata is stored in the adjacent `aquasense_random_forest.metadata.json`. The artifact was recreated using the existing stratified 80/20 split (`random_state=42`) and fitted only on its 2,620 training rows. The 656 test rows were not used for fitting.

Single-sample and batch prediction functions require the exact nine Phase 3 feature names in their training order. Missing values are handled by the fitted pipeline's training-only median imputer; non-numeric and infinite values, missing/extra features, and misordered columns are rejected. No physical measurement limits are assumed. Outputs map `0` to non-potable and `1` to potable. Returned probabilities are **model-estimated probabilities**, not guaranteed confidence, laboratory results, or proof of safety.

Example:

```python
import pandas as pd

from src.prediction import load_saved_model, predict_single_sample, predict_samples

model = load_saved_model()
batch_features = pd.read_csv("path/to/samples.csv")
# Direct prediction requires exactly the nine training columns in training order.
single = predict_single_sample(model, batch_features.iloc[0])
batch = predict_samples(model, batch_features)
```

Joblib artifacts use Python pickle serialization and should only be loaded from a trusted source. The Streamlit frontend that uses this backend is described below.

## Phase 7: Streamlit frontend

The application entry point is [`app/streamlit_app.py`](app/streamlit_app.py); CSV and session-history helpers are in [`app/helpers.py`](app/helpers.py). From the project root, install the requirements in an activated environment if needed, then launch:

```powershell
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dashboard provides an overview, single-sample form, batch CSV upload/results/download, dataset exploration, and session-only prediction history with a clear-history action. Single inputs can be left blank for the fitted median imputer. Batch files must include all nine features; columns may be supplied in any order, and additional columns are preserved in the exported CSV but excluded from inference. The output adds predicted class/label and per-class model-estimated probabilities. Prediction history is kept only in the current Streamlit session; no database or external service is used.

The exploration page reuses the project visualization helpers for Potability distribution, feature distributions, correlations, and feature comparisons. Predictions and displayed probabilities are educational model estimates—not laboratory results, guaranteed confidence, or proof of drinking-water safety. Dataset provenance, units, and target-label meaning remain unconfirmed.

The artifact was created with NumPy 2.2.6, scikit-learn 1.6.1, and Joblib 1.5.0. Those versions are constrained in `requirements.txt` to preserve model-loading compatibility. Other dependencies remain unpinned unless otherwise needed.

## Streamlit Community Cloud deployment

The app has **not** been deployed. The repository is already configured on GitHub; confirm dataset provenance and redistribution terms before further public distribution. For a Community Cloud deployment:

1. Select the repository and `main` branch in Streamlit Community Cloud. The source dataset, model artifact, and metadata sidecar are part of the project.
2. Set the main file path to `app/streamlit_app.py` and select Python 3.11 where the deployment settings offer a Python version.
3. Deploy, then verify the overview, single prediction, batch CSV download, visualizations, and session history.

No secrets, database, external API, or additional Streamlit configuration file is required. The repository is on `main` and has a configured GitHub `origin`; the Streamlit app has not been deployed. Confirm dataset provenance, redistribution rights, and attribution requirements before any further public distribution.

The final report is [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md). Application screenshot guidance is in [`reports/screenshots/README.md`](reports/screenshots/README.md); no screenshots have been captured or fabricated.

## Eight-phase development roadmap

1. **Foundation and project architecture** — create the repository scaffold, baseline documentation, and development setup.
2. **Dataset integration and exploratory analysis** — document and validate the source dataset; examine its quality, distributions, and relationships. This phase is implemented.
3. **Data preparation and feature engineering** — split the data reproducibly and implement train-only imputation and model-specific scaling. This phase is implemented.
4. **Model development** — train Logistic Regression, Decision Tree, and Random Forest baselines using training-only preprocessing. This phase is implemented; evaluation remains in Phase 5.
5. **Analysis and interpretability** — evaluate the three baseline models and interpret their test errors and fitted feature usage. This phase is implemented; see the limitations above.
6. **Prediction engine and backend integration** — persist and load the selected fitted pipeline, validate inference inputs, and generate single/batch predictions. This phase is implemented.
7. **Streamlit frontend and end-to-end testing** — build the dashboard, integrate the prediction backend, and verify application workflows. This phase is implemented.
8. **Release readiness** — final audit, documentation, and release preparation are complete; Streamlit Community Cloud deployment remains outstanding.

Implementation status for each roadmap phase is recorded in [`PROJECT_STATUS.md`](PROJECT_STATUS.md).

## Project layout

```text
AquaSense-AI/
├── app/          # Streamlit entry point and CSV/history helpers
├── components/   # Reserved for reusable interface components
├── data/         # Water quality source dataset
├── figures/      # Saved Phase 2 exploratory analysis figures
├── models/       # Selected fitted Random Forest pipeline and metadata
├── notebooks/    # Phase 2 EDA, Phase 3 preprocessing, and Phase 4–5 model work
├── reports/
│   ├── figures/  # Saved Phase 3 and Phase 5 evaluation figures
│   ├── screenshots/ # Screenshot note; no captures included
│   ├── FINAL_PROJECT_REPORT.md
│   └── model_comparison.csv
├── src/          # Reusable project source
└── tests/        # Automated tests
```

## Installation

Use Python 3.11 or a compatible newer Python version. From the project root, create and activate a virtual environment, then install the listed dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the Python launcher (`py`) is unavailable, create the environment with an installed Python executable, for example `python -m venv .venv`. Install dependencies only when needed; no packages were installed as part of this workspace task.

## Release status

Local Phase 8 audit and submission preparation are complete. The repository is on `main` with a configured GitHub `origin`; Streamlit Community Cloud deployment has not been performed. Dataset provenance and redistribution terms remain unconfirmed. Predictions and model-estimated probabilities must not be presented as confirmation that water is safe to drink.
