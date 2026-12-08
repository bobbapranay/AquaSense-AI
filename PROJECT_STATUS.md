# AquaSense AI — Project Status

AquaSense AI is an educational water-quality analysis and classification project. Phases 1–8 are implemented locally. The repository uses `main` and the configured GitHub `origin`; Streamlit Community Cloud deployment has not been performed.

## Dataset and processing

The original `data/water_potability.csv` contains 3,276 rows, nine numerical features, and the binary `Potability` target (1,998 class 0; 1,278 class 1). There are no duplicate rows or invalid target labels. Missing values are present in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162). Its SHA-256 is `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`.

The split is stratified 80/20 with `random_state=42`: 2,620 training rows and 656 test rows, with zero index overlap. Median imputation is fitted on training rows only. Logistic Regression also scales inputs; the Decision Tree and Random Forest do not.

## Models and evaluation

The complete scikit-learn pipelines use Logistic Regression (`max_iter=1000`, `random_state=42`), Decision Tree (`max_depth=8`, `min_samples_leaf=2`, `random_state=42`), and Random Forest (`n_estimators=100`, `random_state=42`). No hyperparameter tuning was performed.

Held-out metrics, with potable class 1 as positive:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 |
| Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 |
| Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 |

Random Forest was selected by highest baseline F1-score. It missed 178 of 256 potable test samples. Confusion counts `(TN, FP, FN, TP)` are `(400, 0, 256, 0)`, `(349, 51, 189, 67)`, and `(357, 43, 178, 78)` respectively. Decision Tree's largest impurity importances are `ph` (0.2423), `Chloramines` (0.2036), and `Sulfate` (0.1668); Random Forest's are `ph` (0.1295), `Sulfate` (0.1283), and `Hardness` (0.1215). Logistic Regression's largest absolute standardized coefficients are `Solids` (+0.0604) and `Chloramines` (+0.0423).

## Application and artifacts

`models/aquasense_random_forest.joblib` contains the fitted Random Forest pipeline and median imputer; model metadata is stored alongside it. `src/prediction.py` validates the nine ordered features and supports single and batch prediction. `app/streamlit_app.py` provides single and CSV batch prediction, result download, exploratory visualizations, and session-only prediction history. Prediction probabilities are model estimates, not safety certification.

The notebooks `water_quality_analysis.ipynb`, `data_preprocessing.ipynb`, `model_development.ipynb`, and `model_evaluation.ipynb` each contain one Python code cell and no Markdown cells. The project remains modular under `src/` and `app/`; existing tests are in `tests/`.

## Verification

The dataset hash is unchanged. The notebooks parse as valid JSON, preserve their original executable code order, and run in an isolated project copy. `python -m pytest -q` result: **83 passed**, with 36 Seaborn `PendingDeprecationWarning` messages. Streamlit startup, model loading, and single/batch prediction have been verified.

## Limitations

Dataset provenance, licensing, measurement units, collection context, and target-label meaning remain unconfirmed. Feature correlations and model importances are descriptive, not causal. Results are based on one held-out split; Random Forest recall is limited. The app is for educational analysis only and does not establish drinking-water safety. No application screenshots are included; see `reports/screenshots/README.md`.
