# AquaSense AI — Final Project Report

AquaSense AI is an educational water-quality analysis and classification project with exploratory analysis, leakage-aware preprocessing, three baseline classifiers, a persisted Random Forest pipeline, and a Streamlit dashboard. Predictions are model estimates and do not establish drinking-water safety.

## Dataset and method

The original `data/water_potability.csv` contains 3,276 records, nine numerical features, and a binary `Potability` target. It has 1,998 class-0 samples and 1,278 class-1 samples, no duplicate rows, and no invalid target labels. Missing values occur in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162). The source file SHA-256 is `904004bde729bfe3d2e195f46343bceead09e32a0eb95bb8184e7e20e029b2bf`.

The stratified 80/20 split (`random_state=42`) contains 2,620 training and 656 test records. Median imputers are fitted only on training rows. Logistic Regression also uses `StandardScaler`; Decision Tree and Random Forest retain their original feature scales. No original observations were removed or changed.

IQR screening (1.5 times the interquartile range) flags 46 `ph`, 83 `Hardness`, 47 `Solids`, 61 `Chloramines`, 41 `Sulfate`, 11 `Conductivity`, 25 `Organic_carbon`, 33 `Trihalomethanes`, and 19 `Turbidity` observations. The flags do not prove invalid measurements. No feature pair meets the |r| ≥ 0.90 screening threshold; feature-target correlations are weak (−0.0300 to 0.0337). Dataset units and provenance are unconfirmed.

## Models and measured results

The scikit-learn pipelines use Logistic Regression (`max_iter=1000`, `random_state=42`), Decision Tree (`max_depth=8`, `min_samples_leaf=2`, `random_state=42`), and Random Forest (`n_estimators=100`, `random_state=42`). All fitting and preprocessing use training data only; the fixed baselines were not tuned. Potable water (`Potability = 1`) is the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.609756 | 0.000000 | 0.000000 | 0.000000 |
| Decision Tree | 0.634146 | 0.567797 | 0.261719 | 0.358289 |
| Random Forest | 0.663110 | 0.644628 | 0.304688 | 0.413793 |

Confusion counts `(TN, FP, FN, TP)` are Logistic Regression `(400, 0, 256, 0)`, Decision Tree `(349, 51, 189, 67)`, and Random Forest `(357, 43, 178, 78)`. Random Forest was selected for the highest baseline F1-score, but its recall is limited: 178 of 256 potable test samples were missed.

The largest Decision Tree impurity importances are `ph` (0.2423), `Chloramines` (0.2036), and `Sulfate` (0.1668). Random Forest ranks `ph` (0.1295), `Sulfate` (0.1283), and `Hardness` (0.1215) highest. Logistic Regression's largest absolute standardized coefficients are `Solids` (+0.0604) and `Chloramines` (+0.0423). These values describe fitted-model behavior and do not establish causation.

## Prediction application

The fitted Random Forest pipeline and median imputer are stored in `models/aquasense_random_forest.joblib`, with metadata alongside. Prediction validates the nine ordered features, imputes supported missing values, and rejects invalid non-numeric or infinite values. The Streamlit app at `app/streamlit_app.py` supports single-sample and batch CSV prediction, downloadable results, dataset visualizations, and session-only prediction history.

## Verification and limitations

The notebooks each contain one continuous Python code cell and no Markdown cells. The complete test suite passes (**83 passed**; 36 Seaborn `PendingDeprecationWarning` messages). Consolidated notebook execution, saved-model loading, single/batch prediction, and Streamlit startup were verified. The source CSV hash remains unchanged.

The dataset's provenance, license, collection context, measurement units, and target-label meaning have not been independently confirmed. Results come from one held-out split; independent validation is needed to assess generalization. Neither the classifier nor its model-estimated probabilities are laboratory results, regulatory determinations, or proof that water is safe to drink. Streamlit Community Cloud deployment has not been performed.
