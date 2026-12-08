# AquaSense AI — Project Status

## Project overview

AquaSense AI is a water quality analysis project for the VOIS AICTE Batch 2 (2026–2027) programme. Phases 1–7 are implemented, and the Phase 8 local audit/report preparation is complete. GitHub publication and Streamlit Community Cloud deployment have not been performed.

## Eight-phase roadmap

1. **Foundation and project architecture** — complete.
2. **Dataset integration and exploratory analysis** — complete.
3. **Data preparation and feature engineering** — complete.
4. **Model development** — complete; three classifiers trained with training-only preprocessing.
5. **Evaluation and interpretability** — complete; actual held-out metrics, confusion matrices, and fitted-feature interpretations generated.
6. **Prediction engine and backend integration** — complete; selected pipeline persisted, validated, loaded, and used for single/batch prediction.
7. **Streamlit frontend and end-to-end testing** — complete; dashboard and prediction workflows verified.
8. **Release readiness** — local audit, documentation, report, and deployment instructions prepared; publication/deployment remain pending approval and dataset rights confirmation.

## Current phase and status

- **Current phase:** Phase 8 local audit and submission preparation are complete.
- **Publication/deployment:** Not performed; awaiting explicit approval, GitHub setup, and dataset rights/provenance confirmation.
- All three Phase 4 classifiers were fitted on training data only. Phase 5 generated predictions on the retained test partition for evaluation only; it did not refit models, tune parameters, or preprocess using test data.

## Dataset and split

- **Source:** `data/water_potability.csv`; loaded and validated through the existing `src/data_loader.py`.
- **Dimensions:** 3,276 rows × 10 columns; nine numerical features and binary `Potability` target.
- **Split:** Scikit-learn `train_test_split`, 80/20, `random_state=42`, stratified on the target.
- **Training:** 2,620 rows × 9 features; class counts `{0: 1598, 1: 1022}` (60.99% / 39.01%).
- **Testing:** 656 rows × 9 features; class counts `{0: 400, 1: 256}` (60.98% / 39.02%).
- Both classes occur in both partitions. Original indices are preserved; train/test index overlap is zero.
- The source CSV SHA-256 remained `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`; it was not modified.

## Phase 4 models and training workflow

- `src/model_training.py` builds complete scikit-learn `Pipeline` objects and exposes individual model builders/trainers plus `train_all_models` and `train_models_on_split`.
- The workflow uses the existing Phase 3 loader and stratified split. The test partition is retained in `TrainingRun.split` but is not supplied to any `.fit()` call.
- **Logistic Regression:** Phase 3 median imputation and `StandardScaler`; `max_iter=1000`, `random_state=42`.
- **Decision Tree:** Phase 3 median imputation without scaling; baseline `max_depth=8`, `min_samples_leaf=2`, `random_state=42`.
- **Random Forest:** Phase 3 median imputation without scaling; `n_estimators=100`, `random_state=42`.
- Training input validation rejects missing/unexpected features, non-numeric features, misaligned feature/target indices, missing/non-binary labels, and incomplete model pipelines.
- All three classifiers were fitted successfully using the actual 2,620-row, 9-feature training partition. The held-out 656-row test partition was not used for training or model selection.
- Phase 4 training did not perform test-set prediction, evaluation, comparison, or tuning; Phase 5 results are recorded below.
- Notebook: `notebooks/model_development.ipynb`, containing all 15 requested sections. All 11 code cells executed sequentially.

## Phase 3 architecture and findings

- `src/preprocessing.py` reuses the existing loader and provides feature/target separation, stratified splitting, split metadata, scikit-learn `Pipeline` / `ColumnTransformer` preprocessing configurations, train-only fitting, test-only transformation with the fitted pipeline, and learned preprocessing metadata.
- All pipelines use `SimpleImputer(strategy="median")`. The observed training-only median statistics were: `ph` 7.035037, `Hardness` 196.928061, `Solids` 20866.335842, `Chloramines` 7.118162, `Sulfate` 333.073546, `Conductivity` 424.941336, `Organic_carbon` 14.214780, `Trihalomethanes` 66.565709, and `Turbidity` 3.969602.
- The Logistic Regression preprocessing pipeline adds `StandardScaler`; Decision Tree and Random Forest preprocessing do not scale features. No classifier objects are created.
- Train and test transformed arrays contain no missing values. Imputer statistics match the training partition medians; test rows are only transformed and do not influence fitted medians or scaler parameters.
- `src/feature_analysis.py` summarizes count, mean, median, standard deviation, min/max/range, correlation with the target, target-group means/differences, and feature-pair correlations.
- No feature pair met the high-correlation screening threshold of |r| ≥ 0.90. Feature-target correlations were weak (from -0.0300 to 0.0337); correlation does not imply causation or establish potability.
- Target-group mean differences are descriptive and retain their dataset units, which have not yet been confirmed.
- Phase 3 charts are saved under `reports/figures/`. Existing Phase 2 EDA figures remain under top-level `figures/`; they were not moved or overwritten.
- Notebook: `notebooks/data_preprocessing.ipynb`, with all 15 requested sections. All 14 code cells executed sequentially against the project dataset.

## Completed work

### Phase 1

- Verified requested directories, initial package files, dependency manifest, documentation, `.gitignore`, and Git branch `main`.
- No commit or push was made.

### Phase 2

- Preserved the original dataset and existing loader/visualization modules, EDA notebook, tests, and six Phase 2 figures.
- Phase 2 figures in this workspace are under `figures/`; no unrelated migration was made.

### Phase 3

- Created `src/preprocessing.py` and `src/feature_analysis.py`.
- Created `tests/test_preprocessing.py` without weakening existing tests.
- Created and executed `notebooks/data_preprocessing.ipynb`.
- Generated three figures under `reports/figures/`: `phase3_feature_distributions.png`, `phase3_feature_correlations.png`, and `phase3_potability_comparison.png`.
- Updated `README.md` and this status file with the implemented workflow and actual verification results.
- No packages were installed.

### Phase 4

- Created `src/model_training.py` and `tests/test_model_training.py`.
- Created and executed `notebooks/model_development.ipynb`.
- Fit Logistic Regression, Decision Tree, and Random Forest complete pipelines on the actual training partition only.
- Added synthetic-data coverage for pipeline construction, individual training, split-only fitting, reproducibility, input validation, and all-model workflow behavior.
- Updated `README.md` and this status file. No model artifacts were serialized; no packages were installed.

### Phase 5

- Created `src/model_evaluation.py` with prediction generation, potable-positive binary metrics, confusion matrices, comparison-table construction, F1-based selection, tree importances, Logistic Regression coefficients, and report artifact saving.
- Created `tests/test_model_evaluation.py` with synthetic metric, fitting boundary, feature mapping, model selection, input validation, and artifact checks. Existing tests were preserved.
- Created and executed `notebooks/model_evaluation.ipynb`; all 16 code cells ran sequentially against the source dataset and saved their outputs.
- Recreated the existing stratified 80/20 split (`random_state=42`): 2,620 training rows and 656 test rows. All three models evaluated the same 656 test rows. Training and preprocessing were fit on the training partition only.
- Actual held-out results (potable class `1` as positive):

  | Model | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 | 400 | 0 | 256 | 0 |
  | Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 | 349 | 51 | 189 | 67 |
  | Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 | 357 | 43 | 178 | 78 |

- Random Forest has the highest value for each of the four reported metrics on this split. It is the selected candidate using the highest test F1-score criterion. Its recall is low relative to its precision; the precision-recall gap is about 0.340, so the selected baseline does not provide a strong operational balance. Logistic Regression predicts all test observations as non-potable at its default threshold.
- Decision Tree's largest impurity importances are `ph` (0.2423), `Chloramines` (0.2036), and `Sulfate` (0.1668). Random Forest's are `ph` (0.1295), `Sulfate` (0.1283), and `Hardness` (0.1215). Logistic Regression's largest absolute standardized coefficient is `Solids` (+0.0604), followed by `Chloramines` (+0.0423). These measures describe model usage, not causation; Logistic Regression coefficients are not directly comparable to tree importance.
- Saved `reports/model_comparison.csv` and seven non-empty PNG figures under `reports/figures/`: comparison, three confusion matrices, two tree feature-importance charts, and the Logistic Regression coefficient chart.
- No hyperparameter tuning, serialization, prediction engine, deployment, or frontend was added. Dataset provenance, sampling context, measurement units, and target-label meaning remain unconfirmed; model outputs are not laboratory safety proof.
- Updated README and this status file with the actual results and limitations.

### Phase 6

- Created `src/prediction.py` with the selected-model training/save workflow, trusted-artifact loading and metadata validation, ordered feature-schema validation, single-sample and batch prediction, and output labels/probabilities.
- Recreated the existing stratified 80/20 split using `random_state=42`. The Random Forest pipeline from Phase 4 was fitted only on `X_train`/`y_train` (2,620 rows); the 656 test rows were not used for fitting.
- Saved the complete fitted pipeline, including median imputation, at `models/aquasense_random_forest.joblib`. Saved its JSON sidecar at `models/aquasense_random_forest.metadata.json` with the model identifier, nine feature names, target mapping, split configuration, preprocessing, classifier configuration, and training-row count.
- Loading verifies the metadata, fitted pipeline type/steps, Random Forest class, exact feature names/order, median-imputation/no-scaling configuration, and baseline estimator parameters. Since joblib uses pickle, only trusted project-generated artifacts should be loaded.
- Single and batch functions map `0` to non-potable and `1` to potable. Missing values pass through the fitted training-only median imputer; non-numeric, infinite, missing/extra, and reordered features are rejected. No physical measurement limits are assumed.
- Probability outputs are explicitly labeled model-estimated probabilities and are not confidence guarantees or proof of safety.
- Added `tests/test_prediction.py` for model persistence/loading, single/batch consistency, labels/probability outputs, schema/input validation, imputation, and train-only fitting. Existing tests remain intact.
- Example from the saved model on the first source row (which has a missing feature): predicted class `0` (non-potable), with model-estimated probabilities 0.84 for non-potable and 0.16 for potable. The first three rows of a batch predicted `0`, `0`, and `0`; outputs include per-class probabilities.
- No Streamlit frontend, deployment, package installation, dataset changes, or Git commit/push occurred. Updated README and this status file.

### Phase 7

- Created `app/streamlit_app.py` with overview, single prediction, batch CSV prediction/download, dataset exploration, and session-history pages.
- Added `app/helpers.py` for UTF-8 batch CSV parsing, schema validation, prediction output assembly, downloadable CSV serialization, and bounded session-only history.
- The frontend loads the saved model through the Phase 6 prediction API and Streamlit resource caching. Dataset loading uses the existing loader and Streamlit data caching; all four analysis views use the existing visualization helpers.
- Single-sample fields support blank values for the model's median imputer. Batch uploads require all nine feature columns; input order may vary, extra columns are retained in downloads but excluded from inference, and invalid values/headers are reported.
- Batch downloads retain original columns and append predicted class/label and both model-estimated probability columns. Prediction history is stored only in Streamlit session state (maximum 100 records) and can be cleared.
- App tests cover startup, single prediction using the saved model, visualizations, batch CSV validation/prediction/download structure, and session history. No database or external storage was added.
- Streamlit is available in the existing environment. `streamlit run app/streamlit_app.py` returned HTTP 200 in a startup smoke test. No package installation, model retraining, dataset/model-artifact modification, deployment, or Git commit/push occurred.
- Updated README and this status file. Phase 8 remains pending approval.

### Phase 8 — Local audit and release preparation

- Audited source, app, tests, notebooks, artifacts, requirements, ignore rules, and documentation. Required data/model/application/report assets are present; the dataset and model artifact are not ignored.
- Updated `requirements.txt` to constrain NumPy 2.2.6, scikit-learn 1.6.1, and Joblib 1.5.0 to match the versions used by the serialized model. No packages were installed.
- Extended `.gitignore` for Streamlit secrets, generic secrets files, log files, and local cache data. Required dataset, model, metadata, report, and application files remain eligible for inclusion.
- Added `reports/FINAL_PROJECT_REPORT.md` with the actual Phase 5 metrics and limitations.
- No screenshot files existed. Added `reports/screenshots/README.md` listing genuine application views to capture; no screenshots are claimed or fabricated.
- Updated README with project features, install/launch instructions, usage examples, Community Cloud manual steps, runtime/model dependency constraints, and the safety disclaimer.
- All notebooks parse as valid JSON. The Phase 5 evaluation notebook has 16/16 persisted code-cell execution counts and outputs. The Phase 2–4 notebooks have no saved execution counts/output in their current files; these were not rerun during the final audit, and the Phase 4 notebook in particular was not rerun to avoid retraining models.
- Git is on `main`, with no staged or tracked diffs, no commits, and no configured remote. All project files are untracked because the repository has no commits. Required assets are not ignored. Suggested initial commit message (not created): `Finalize AquaSense AI release package`. Publication is not ready until an approved GitHub remote/initial commit is provided and dataset redistribution terms are confirmed.
- Final `python -m compileall -q src app tests` passed; `python -m pytest -q` passed with **83 passed, 0 failed, 0 skipped** and 36 Seaborn `PendingDeprecationWarning` messages.
- The standalone `streamlit` command is not on PATH. The installed Streamlit 1.58.0 module was started with `python -m streamlit run app/streamlit_app.py`; its HTTP smoke test returned **200**, and the smoke-test process was stopped.
- Final saved-model check loaded the fitted Random Forest pipeline and confirmed all nine feature names and the 2,620-row metadata. The first source row produced class `0` (Non-potable), with estimated probabilities 0.84/0.16; a three-row batch produced classes `[0, 0, 0]`. A batch CSV export round-trip retained the nine input fields and appended four prediction fields (13 columns total).
- Final integrity check confirmed the dataset SHA-256 remains `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`. Required data, model, metadata, app, and report assets are not ignored.
- Streamlit Community Cloud deployment was not attempted; no account or repository access was assumed. README contains manual deployment steps using `app/streamlit_app.py`.

## Verification results

- **Python compilation:** `python -m compileall -q src app tests` — passed.
- **Full tests:** `python -m pytest -q` — **83 passed, 0 failed, 0 skipped**, including all Phase 1–6 tests and the Phase 7 tests. There are 36 Seaborn `PendingDeprecationWarning` messages from box-plot rendering (9 in preprocessing tests, 9 in Streamlit app tests, and 18 in visualization tests).
- **Phase 4 notebook:** JSON valid; 15/15 required sections present; 11/11 code cells executed sequentially without errors.
- **Phase 5 notebook:** JSON valid; all 19 requested sections present; 16/16 code cells executed sequentially against the actual dataset without errors. Actual metric tables and interpretation outputs are persisted in notebook cells.
- **Classifier fitting:** all three actual-data pipelines fit successfully; each classifier learned both classes and the expected nine-feature input shape.
- **Training/evaluation boundary:** Phase 4 workflow tests verify all `.fit()` calls receive only training indices. The Phase 5 evaluation test replaces model `.fit()` methods with failures and confirms evaluation makes predictions without fitting or altering the split. Notebook workflow passes the existing split to the training-only workflow; all three models use the same test rows.
- **Preprocessing integrity:** each classifier pipeline includes the Phase 3 preprocessor; Logistic Regression includes scaling, while both trees omit scaling. The imputer/scaler are fit as pipeline steps during training.
- **Split checks:** Train/test shapes `(2620, 9)` and `(656, 9)`; both labels present in both splits; index overlap 0.
- **Imputation/scaling checks:** No transformed missing values; each learned imputer statistic matches the training-only median. Logistic Regression outputs are standardized; tree pipeline outputs remain unscaled.
- **Feature charts:** All three Phase 3 PNG files were checked for PNG signature, non-zero dimensions, and non-empty content.
- **Phase 5 metrics and confusion matrices:** Metric counts agree with the `[0, 1]` row-actual/column-predicted matrix convention; TP/TN/FP/FN test assertions passed. Feature-extraction tests verify names and fitted values align with the nine original inputs.
- **Phase 5 artifacts:** Comparison CSV and all seven non-empty evaluation figures exist under the requested report locations.
- **Phase 6 model artifact:** `models/aquasense_random_forest.joblib` and its metadata sidecar exist and load successfully. The loaded classifier is a fitted `RandomForestClassifier`; its complete pipeline has all nine original features in the required order and uses the Phase 3 median imputer.
- **Phase 6 prediction smoke test:** Single-sample prediction handled a source row with a missing value; batch prediction worked for three rows and agreed with the single-sample API. Predicted classes and model-estimated probabilities were returned.
- **Phase 6 training boundary:** The training workflow spy verifies that the fitter receives precisely the training indices and no test rows.
- **Phase 6 compilation:** `python -m compileall -q src tests` — passed.
- **Phase 7 startup:** `streamlit run app/streamlit_app.py` returned HTTP 200; AppTest startup, single prediction, and dataset visualization page completed without app exceptions.
- **Phase 7 batch/history:** CSV integration verified original columns are preserved, prediction outputs are appended, downloaded CSV parses correctly, and session history appends, caps, displays, and clears records.
- **Source integrity:** CSV SHA-256 unchanged.
- **Final source/model integrity:** The source CSV hash matches the Phase 1–7 baseline; the existing model artifact loads as the selected fitted Random Forest pipeline with its metadata. Phase 8 did not retrain or alter the model.
- **Phase 8 final compilation/tests:** `python -m compileall -q src app tests` — passed; `python -m pytest -q` — **83 passed, 0 failed, 0 skipped**, with 36 Seaborn `PendingDeprecationWarning` messages.
- **Phase 8 application smoke test:** The `streamlit` executable was not on PATH, so the installed Streamlit module was launched with `python -m streamlit run app/streamlit_app.py`; HTTP returned **200**. The temporary smoke-test process was stopped.
- **Phase 8 prediction/export check:** The saved fitted Random Forest and nine-feature schema loaded. Single prediction, three-row batch, CSV serialization/reload, and 13-column export structure were verified without fitting or modifying the model.
- **Phase 8 dataset integrity:** SHA-256 `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`, unchanged from the baseline.
- **Deployment readiness:** Root-relative dataset/model paths work; required assets are not ignored. Community Cloud deployment remains unverified because no deployment occurred.
- **Scope check:** No hyperparameter tuning, package installation, deployment, or Git commit/push occurred. The existing Streamlit frontend and saved pipeline were audited without changing the model.
- **Environment:** Python 3.11.9. Required data-science libraries and pytest were already available. Jupyter and ipykernel are absent, so notebook code cells were executed sequentially with the existing Python runtime; no installation was performed.
- **Git:** Branch `main`; no remote or commits; no commit or push made. No staged or tracked changes; project files remain untracked pending initial publication.

## Known limitations and pending work

- Dataset provenance, license, collection context, measurement units, and target-label definition remain unconfirmed.
- Dataset statistics and correlations are descriptive only; no causal conclusions, model-based importance, or safety claims are made.
- The F1-selected model reflects one held-out split; its selection is not an independent estimate of future performance. Further validation on independent, representative data is necessary.
- Dataset provenance, collection context, units, and label definition remain unconfirmed. Predictions and feature interpretations are not proof of drinking-water safety; use laboratory testing and applicable regulatory guidance.
- The environment does not currently have Jupyter/ipykernel installed; opening the notebook in an interactive Jupyter kernel may require a separately approved dependency installation.
- Seaborn emits pending-deprecation warnings in existing and new box-plot visualizations; they do not fail tests.
- Joblib artifacts use pickle serialization and must come from a trusted source.
- Dataset redistribution rights/provenance must be confirmed before a public release.
- No application screenshots are included; capture the views listed in `reports/screenshots/README.md` from the real running app before submission if screenshots are required.
- Phase 2–4 notebook source files do not retain execution outputs/counters; model-training notebooks were not rerun in this final audit to honor the no-retraining requirement.
- GitHub publication and Streamlit Community Cloud deployment are pending explicit user approval.
