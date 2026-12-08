"""Held-out evaluation, interpretation, and reporting for fitted model pipelines."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from src.data_loader import FEATURE_COLUMNS
from src.model_training import TrainingRun, train_all_models
from src.preprocessing import DatasetSplit, MODEL_NAMES, split_dataset

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"
DEFAULT_FIGURE_DIR = DEFAULT_REPORT_DIR / "figures"
POSITIVE_LABEL = 1
CLASS_LABELS = ("Non-potable (0)", "Potable (1)")


@dataclass(frozen=True)
class ModelEvaluation:
    """Test-set outputs and metrics for one fitted classifier pipeline."""

    model_name: str
    predictions: np.ndarray
    confusion_matrix: np.ndarray
    metrics: dict[str, float | int]
    test_sample_count: int


@dataclass(frozen=True)
class EvaluationReport:
    """Comparable test-set results and the F1-selected model identifier."""

    results: dict[str, ModelEvaluation]
    comparison: pd.DataFrame
    best_model: str


def _validate_binary_labels(labels: Sequence[object], name: str) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"{name} must contain only non-missing binary labels 0 and 1")
    return values


def calculate_confusion_matrix(
    y_true: Sequence[object], y_pred: Sequence[object]
) -> np.ndarray:
    """Return a fixed-order 2×2 matrix: rows actual, columns predicted (0, 1)."""
    actual = _validate_binary_labels(y_true, "y_true")
    predicted = _validate_binary_labels(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must contain the same number of labels")
    return confusion_matrix(actual, predicted, labels=[0, 1])


def calculate_classification_metrics(
    y_true: Sequence[object], y_pred: Sequence[object]
) -> dict[str, float | int]:
    """Calculate binary metrics with potable water (class 1) as positive."""
    actual = _validate_binary_labels(y_true, "y_true")
    predicted = _validate_binary_labels(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must contain the same number of labels")

    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    return {
        "Accuracy": float(accuracy_score(actual, predicted)),
        "Precision": float(
            precision_score(
                actual,
                predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "Recall": float(
            recall_score(
                actual,
                predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "F1-score": float(
            f1_score(
                actual,
                predicted,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "TP": true_positive,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
    }


def _validate_test_features(features: pd.DataFrame) -> None:
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("X_test must be a non-empty pandas DataFrame")
    if not features.columns.is_unique:
        raise ValueError("Test feature names must be unique")
    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    extra = [column for column in features if column not in FEATURE_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        raise ValueError(f"Test feature columns are incompatible ({'; '.join(details)})")
    non_numeric = [
        column
        for column in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(features[column])
    ]
    if non_numeric:
        raise ValueError(f"Test features must be numeric: {', '.join(non_numeric)}")


def generate_predictions(model: Pipeline, X_test: pd.DataFrame) -> np.ndarray:
    """Generate predictions from a fitted pipeline without fitting or refitting."""
    _validate_test_features(X_test)
    if not isinstance(model, Pipeline):
        raise ValueError("model must be a fitted scikit-learn Pipeline")
    try:
        check_is_fitted(model)
    except NotFittedError as exc:
        raise ValueError("model pipeline must be fitted before evaluation") from exc
    predictions = np.asarray(model.predict(X_test))
    _validate_binary_labels(predictions, "model predictions")
    return predictions


def evaluate_model(
    model_name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> ModelEvaluation:
    """Evaluate one already-fitted model pipeline on a held-out test partition."""
    if model_name not in MODEL_DISPLAY_NAMES:
        raise ValueError(f"Unsupported model name: {model_name}")
    _validate_test_features(X_test)
    if not isinstance(y_test, pd.Series) or not y_test.index.equals(X_test.index):
        raise ValueError("y_test must be a Series aligned with X_test row indices")
    actual = _validate_binary_labels(y_test.to_numpy(), "y_test")
    predictions = generate_predictions(model, X_test)
    matrix = calculate_confusion_matrix(actual, predictions)
    metrics = calculate_classification_metrics(actual, predictions)
    return ModelEvaluation(
        model_name=model_name,
        predictions=predictions,
        confusion_matrix=matrix,
        metrics=metrics,
        test_sample_count=len(actual),
    )


def build_comparison_table(
    results: Mapping[str, ModelEvaluation],
) -> pd.DataFrame:
    """Build the required four-metric comparison table in stable model order."""
    missing = [name for name in MODEL_NAMES if name not in results]
    extra = [name for name in results if name not in MODEL_DISPLAY_NAMES]
    if missing or extra:
        raise ValueError(
            f"Model results must contain exactly the three supported models; "
            f"missing={missing}, unexpected={extra}"
        )

    rows = []
    for model_name in MODEL_NAMES:
        metrics = results[model_name].metrics
        rows.append(
            {
                "Model": MODEL_DISPLAY_NAMES[model_name],
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "F1-score": metrics["F1-score"],
            }
        )
    return pd.DataFrame(
        rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"]
    )


def select_best_model(comparison: pd.DataFrame) -> str:
    """Select the highest test F1-score; stable row order resolves exact ties."""
    required_columns = {"Model", "F1-score"}
    if not required_columns.issubset(comparison.columns) or comparison.empty:
        raise ValueError("Comparison table must contain Model and F1-score columns")
    if comparison["F1-score"].isna().any():
        raise ValueError("F1-score values must not be missing")
    winner_index = comparison["F1-score"].astype(float).idxmax()
    return str(comparison.loc[winner_index, "Model"])


def evaluate_models(
    models: Mapping[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series
) -> EvaluationReport:
    """Evaluate all three fitted pipelines on the same untouched test rows."""
    missing = [name for name in MODEL_NAMES if name not in models]
    extra = [name for name in models if name not in MODEL_DISPLAY_NAMES]
    if missing or extra:
        raise ValueError(
            f"Expected exactly the three fitted models; missing={missing}, "
            f"unexpected={extra}"
        )
    _validate_test_features(X_test)
    if not isinstance(y_test, pd.Series) or not y_test.index.equals(X_test.index):
        raise ValueError("y_test must be a Series aligned with X_test row indices")

    results = {
        name: evaluate_model(name, models[name], X_test, y_test)
        for name in MODEL_NAMES
    }
    comparison = build_comparison_table(results)
    return EvaluationReport(
        results=results,
        comparison=comparison,
        best_model=select_best_model(comparison),
    )


def extract_tree_feature_importance(
    model: Pipeline, model_name: str
) -> pd.DataFrame:
    """Return fitted tree impurity importances paired with original feature names."""
    if model_name not in ("decision_tree", "random_forest"):
        raise ValueError("Tree feature importance is available for tree models only")
    if not isinstance(model, Pipeline):
        raise ValueError("model must be a fitted scikit-learn Pipeline")
    try:
        check_is_fitted(model)
    except NotFittedError as exc:
        raise ValueError("model pipeline must be fitted before interpretation") from exc

    classifier = model.named_steps.get("classifier")
    if not isinstance(classifier, (DecisionTreeClassifier, RandomForestClassifier)):
        raise ValueError(f"{model_name} must contain a fitted tree classifier")
    transformer = model.named_steps["preprocessing"].named_steps["preprocessor"]
    feature_names = transformer.get_feature_names_out().tolist()
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    if len(feature_names) != len(importances):
        raise ValueError("Tree importance count does not match transformed feature names")
    if not np.isfinite(importances).all() or (importances < 0).any():
        raise ValueError("Tree feature importances must be finite and non-negative")
    return (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def extract_logistic_regression_coefficients(model: Pipeline) -> pd.DataFrame:
    """Return binary Logistic Regression coefficients on standardized features."""
    if not isinstance(model, Pipeline):
        raise ValueError("model must be a fitted scikit-learn Pipeline")
    try:
        check_is_fitted(model)
    except NotFittedError as exc:
        raise ValueError("model pipeline must be fitted before interpretation") from exc
    classifier = model.named_steps.get("classifier")
    if not isinstance(classifier, LogisticRegression):
        raise ValueError("model must contain a fitted Logistic Regression classifier")
    if classifier.coef_.shape[0] != 1:
        raise ValueError("Coefficient extraction expects a binary Logistic Regression model")

    transformer = model.named_steps["preprocessing"].named_steps["preprocessor"]
    feature_names = transformer.get_feature_names_out().tolist()
    coefficients = classifier.coef_[0]
    if len(feature_names) != len(coefficients):
        raise ValueError("Coefficient count does not match transformed feature names")
    return (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Coefficient": coefficients,
                "Absolute coefficient": np.abs(coefficients),
            }
        )
        .sort_values("Absolute coefficient", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def save_confusion_matrix_figure(
    result: ModelEvaluation, output_path: str | Path
) -> Path:
    """Save an annotated confusion matrix with explicit potable class labels."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 5.5))
    image = axis.imshow(result.confusion_matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        xlabel="Predicted class",
        ylabel="Actual class",
        title=f"{MODEL_DISPLAY_NAMES[result.model_name]} Confusion Matrix",
    )
    axis.tick_params(axis="x", rotation=15)
    threshold = result.confusion_matrix.max() / 2
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{result.confusion_matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if result.confusion_matrix[row, column] > threshold else "black",
                fontsize=12,
            )
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def save_comparison_chart(
    comparison: pd.DataFrame, output_path: str | Path
) -> Path:
    """Save a grouped chart comparing accuracy, precision, recall, and F1."""
    metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
    if not {"Model", *metric_names}.issubset(comparison.columns) or comparison.empty:
        raise ValueError("Comparison table is missing required model metric columns")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(comparison))
    width = 0.19
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, metric in enumerate(metric_names):
        axis.bar(
            positions + (index - 1.5) * width,
            comparison[metric],
            width,
            label=metric,
        )
    axis.set(
        xticks=positions,
        xticklabels=comparison["Model"],
        ylabel="Score",
        ylim=(0, 1),
        title="Held-out Test-set Model Metrics",
    )
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def save_feature_importance_chart(
    importance: pd.DataFrame, model_name: str, output_path: str | Path
) -> Path:
    """Save a horizontal bar chart of a tree model's feature importances."""
    if model_name not in ("decision_tree", "random_forest"):
        raise ValueError("Feature importance chart requires a tree model")
    if not {"Feature", "Importance"}.issubset(importance.columns) or importance.empty:
        raise ValueError("Importance table must contain Feature and Importance")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = importance.sort_values("Importance", ascending=True)
    height = max(5, 0.42 * len(ordered))
    figure, axis = plt.subplots(figsize=(9, height))
    axis.barh(ordered["Feature"], ordered["Importance"], color="steelblue")
    axis.set(
        xlabel="Impurity-based feature importance",
        title=f"{MODEL_DISPLAY_NAMES[model_name]} Feature Importance",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def save_logistic_coefficients_chart(
    coefficients: pd.DataFrame, output_path: str | Path
) -> Path:
    """Save signed Logistic Regression coefficients for standardized features."""
    if not {"Feature", "Coefficient"}.issubset(coefficients.columns) or coefficients.empty:
        raise ValueError("Coefficient table must contain Feature and Coefficient")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = coefficients.sort_values("Coefficient", ascending=True)
    colors = [
        "steelblue" if coefficient > 0 else "indianred"
        for coefficient in ordered["Coefficient"]
    ]
    height = max(5, 0.42 * len(ordered))
    figure, axis = plt.subplots(figsize=(9, height))
    axis.barh(ordered["Feature"], ordered["Coefficient"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set(
        xlabel="Coefficient per one standard-deviation feature increase",
        title="Logistic Regression Coefficients",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def save_evaluation_artifacts(
    report: EvaluationReport,
    models: Mapping[str, Pipeline],
    report_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict[str, Path]:
    """Save the comparison CSV and all requested evaluation/interpretation figures."""
    missing = [name for name in MODEL_NAMES if name not in models]
    if missing:
        raise ValueError(f"Missing fitted models required for artifacts: {missing}")
    output_dir = Path(report_dir)
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Path] = {}
    comparison_path = output_dir / "model_comparison.csv"
    report.comparison.to_csv(comparison_path, index=False)
    artifacts["comparison_csv"] = comparison_path
    artifacts["comparison_chart"] = save_comparison_chart(
        report.comparison, figure_dir / "model_comparison.png"
    )

    for model_name, result in report.results.items():
        artifacts[f"confusion_matrix_{model_name}"] = save_confusion_matrix_figure(
            result, figure_dir / f"confusion_matrix_{model_name}.png"
        )

    for model_name in ("decision_tree", "random_forest"):
        importance = extract_tree_feature_importance(models[model_name], model_name)
        artifacts[f"feature_importance_{model_name}"] = save_feature_importance_chart(
            importance,
            model_name,
            figure_dir / f"feature_importance_{model_name}.png",
        )

    coefficients = extract_logistic_regression_coefficients(
        models["logistic_regression"]
    )
    artifacts["logistic_regression_coefficients"] = (
        save_logistic_coefficients_chart(
            coefficients, figure_dir / "logistic_regression_coefficients.png"
        )
    )
    return artifacts


def evaluate_training_run(
    training_run: TrainingRun,
) -> EvaluationReport:
    """Evaluate a Phase 4 run on its retained test partition only."""
    split: DatasetSplit = training_run.split
    return evaluate_models(training_run.models, split.X_test, split.y_test)


def train_and_evaluate(
    data_path: str | Path | None = None,
) -> tuple[TrainingRun, EvaluationReport]:
    """Run the existing reproducible Phase 4 workflow, then evaluate its test set."""
    training_run = train_all_models(data_path, test_size=0.20, random_state=42)
    report = evaluate_training_run(training_run)
    return training_run, report
