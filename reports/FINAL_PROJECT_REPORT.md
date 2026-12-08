# AquaSense AI — Final Project Report

## Abstract

AquaSense AI is a modular water-quality analysis project that explores a reusable prediction workflow around a labeled water-potability dataset. The project includes exploratory analysis, leakage-aware preprocessing, three baseline classifiers, held-out evaluation, a persisted Random Forest pipeline, and a Streamlit dashboard. Results are educational model estimates and do not establish drinking-water safety.

## Problem statement

Water-quality measurements are used to assess samples, but interpreting a set of measurements can be difficult. This project investigates whether a reproducible machine-learning workflow can classify dataset samples by their supplied Potability label and present its outputs transparently, without replacing laboratory testing or regulatory guidance.

## Objectives

- Organize a modular Python project for data analysis and model development.
- Validate and explore the supplied dataset.
- Reuse a reproducible stratified split and fit preprocessing only on training data.
- Train and compare Logistic Regression, Decision Tree, and Random Forest baselines.
- Provide a validated, single/batch prediction backend and a Streamlit interface.
- Communicate model limitations and avoid presenting predictions as safety certification.

## Dataset description

The supplied `data/water_potability.csv` has 3,276 records, nine numerical input features, and a binary `Potability` target. The feature columns are `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, and `Turbidity`. The target contains 1,998 non-potable (`0`) and 1,278 potable (`1`) records. Missing measurements occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162).

Dataset provenance, licensing/redistribution terms, collection context, measurement units, and target-label definition have not been independently confirmed. The original CSV was not changed; its verified SHA-256 is `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`.

## Data preprocessing

The fixed Phase 3 split is stratified 80:20 with `random_state=42`: 2,620 training records and 656 held-out test records. Median imputation is fitted inside each model pipeline using training features only. Logistic Regression also uses `StandardScaler`; the Decision Tree and Random Forest pipelines do not scale features. The held-out test set was reserved for evaluation and was not used for fitting or preprocessing.

## Models implemented

- **Logistic Regression:** `max_iter=1000`, `random_state=42`; median imputation and standardization.
- **Decision Tree:** `max_depth=8`, `min_samples_leaf=2`, `random_state=42`; median imputation only.
- **Random Forest:** 100 estimators, `random_state=42`; median imputation only.

Each model uses a complete scikit-learn pipeline so its preprocessing remains connected to its classifier.

## Evaluation results and comparison

The following are actual Phase 5 results on the same 656-row test partition. Potable water (`Potability = 1`) is the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 |
| Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 |
| Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 |

Confusion-matrix counts (TN, FP, FN, TP) were Logistic Regression `(400, 0, 256, 0)`, Decision Tree `(349, 51, 189, 67)`, and Random Forest `(357, 43, 178, 78)`. Logistic Regression predicted every test sample as non-potable at its default threshold. Random Forest had the highest scores among these three models, but it still missed 178 of 256 potable test samples.

## Selected model and justification

Random Forest was selected as the preferred baseline because it achieved the highest test-set F1-score (0.413793) among the tested models. Its precision was 0.644628 and recall was 0.304688; this gap reflects limited identification of potable samples. The selection is specific to this dataset and split and is not evidence that the model is universally best or appropriate for real-world safety decisions.

## Application features

The Streamlit app is launched from the project root with `streamlit run app/streamlit_app.py`. It provides:

- Dataset and selected-model overview with a clear disclaimer.
- Single-sample prediction fields for all nine features; blanks use the saved pipeline's median imputer.
- Batch CSV predictions, with original columns retained and prediction/probability columns appended to the downloadable CSV.
- Potability distribution, feature distributions, correlation heatmap, and feature comparisons using the existing visualization module.
- Session-only prediction history with preview and a clear-history action.

The fitted pipeline is stored at `models/aquasense_random_forest.joblib`; its metadata is adjacent. Batch uploads require all nine feature columns. Additional columns are preserved in the exported result but are not passed to the model. Displayed probabilities are model-estimated probabilities, not guaranteed confidence values.

## Limitations

- Dataset provenance, license, collection process, units, and target-label meaning remain unconfirmed.
- The evaluation is based on one held-out split from one dataset; independent representative data is needed to assess generalization.
- Recall is limited, especially for potable samples; false predictions may have meaningful consequences.
- Model importances and coefficients describe fitted-model behavior and do not establish causation.
- No measurement ranges were validated because units and provenance are unknown.
- Neither the classifier nor its probability outputs are laboratory tests, regulatory determinations, or proof that water is safe to drink.

## Future scope

- Confirm dataset rights, provenance, units, and label semantics before public release.
- Seek independent validation and domain review before any practical use.
- After approval, publish the repository and configure Streamlit Community Cloud using `app/streamlit_app.py`; deployment has not been performed.
- Consider future UX, monitoring, and accessibility improvements while preserving safety disclaimers.

## Conclusion

AquaSense AI delivers a reproducible baseline classification workflow and an integrated prediction dashboard. Random Forest led the tested baselines by F1-score, but its recall remains limited. The app is for educational exploration only; laboratory testing and applicable regulatory guidance remain necessary for water-safety decisions.
