# AquaSense AI

AquaSense AI is an educational water-quality analysis and classification project for the VOIS AICTE Batch 2 (2026–2027) programme. It includes exploratory analysis, train-only preprocessing, baseline model evaluation, a reusable prediction pipeline, and a Streamlit dashboard.

## Dataset and workflow

`data/water_potability.csv` contains 3,276 records, nine numerical features, and a binary `Potability` target. There are 1,998 class-0 records and 1,278 class-1 records, no duplicate rows, and no invalid target labels. Missing values occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162). The source file SHA-256 is `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`.

The fixed split is stratified 80/20 (`random_state=42`): 2,620 training and 656 test records. Median imputers are fitted within each training pipeline. Logistic Regression also uses `StandardScaler`; tree models use imputation without scaling. No source observations are removed or altered. IQR screening flags potential outliers but does not establish invalid measurements.

The project uses Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, Streamlit, Jupyter, and pytest. Reusable implementation is in `src/`; the notebooks contain the corresponding analyses and training workflows.

## Baseline evaluation

Potable (`Potability = 1`) is the positive class. The following are the measured Phase 5 results on the held-out test partition:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 |
| Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 |
| Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 |

Random Forest was selected for the highest baseline F1-score. Its recall is limited: it missed 178 of 256 potable test samples. Confusion-matrix counts `(TN, FP, FN, TP)` are Logistic Regression `(400, 0, 256, 0)`, Decision Tree `(349, 51, 189, 67)`, and Random Forest `(357, 43, 178, 78)`.

Tree impurity importance ranks `ph` (0.2423), `Chloramines` (0.2036), and `Sulfate` (0.1668) highest for Decision Tree; for Random Forest the highest are `ph` (0.1295), `Sulfate` (0.1283), and `Hardness` (0.1215). Logistic Regression's largest absolute standardized coefficients are `Solids` (+0.0604) and `Chloramines` (+0.0423). These values describe fitted-model behavior and are not causal evidence.

## Prediction application

The fitted Random Forest pipeline, including median imputation, is stored at `models/aquasense_random_forest.joblib`; its metadata is adjacent. Prediction accepts the nine training features in the required order, imputes supported missing values, and rejects non-numeric and infinite values. Probabilities are model estimates, not guaranteed confidence or proof of safety.

The Streamlit app at `app/streamlit_app.py` provides single-sample and batch CSV prediction, downloadable prediction results, dataset visualizations, and session-only prediction history. Run it from the project root with `streamlit run app/streamlit_app.py`. Dependencies are listed in `requirements.txt`.

## Project files and status

- `src/` — data loading, analysis, preprocessing, training, evaluation, and prediction modules.
- `notebooks/` — one continuous Python code cell per analysis/training notebook.
- `app/` — Streamlit application and CSV/history helpers.
- `models/` — fitted Random Forest pipeline and metadata.
- `figures/`, `reports/` — analysis figures, comparison results, and final report.
- `tests/` — automated project tests.

Phases 1–8 are implemented locally. The repository is on `main` and connected to GitHub `origin`; Streamlit Community Cloud deployment has not been performed. Dataset provenance, units, target-label meaning, and redistribution terms remain unconfirmed. Predictions are not laboratory results, regulatory determinations, or proof that water is safe to drink.
