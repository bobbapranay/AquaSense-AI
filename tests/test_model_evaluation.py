import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_evaluation import (
    MODEL_DISPLAY_NAMES,
    ModelEvaluation,
    build_comparison_table,
    calculate_classification_metrics,
    calculate_confusion_matrix,
    evaluate_models,
    evaluate_training_run,
    extract_logistic_regression_coefficients,
    extract_tree_feature_importance,
    save_evaluation_artifacts,
    select_best_model,
)
from src.model_training import TrainingRun, build_logistic_regression_pipeline, train_models_on_split
from src.preprocessing import split_dataset


@pytest.fixture(scope="module")
def evaluation_run() -> TrainingRun:
    rng = np.random.default_rng(24)
    row_count = 120
    values = rng.normal(size=(row_count, len(FEATURE_COLUMNS)))
    data = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    data["ph"] = data["ph"].mask(np.arange(row_count) % 17 == 0)
    data["Sulfate"] = data["Sulfate"].mask(np.arange(row_count) % 19 == 0)
    data[TARGET_COLUMN] = np.array([0] * 72 + [1] * 48)
    return train_models_on_split(split_dataset(data))


@pytest.fixture(scope="module")
def evaluation_report(evaluation_run):
    return evaluate_training_run(evaluation_run)


def test_binary_metrics_use_potable_class_as_positive():
    actual = [0, 0, 1, 1, 1, 0]
    predicted = [0, 1, 1, 0, 1, 0]

    metrics = calculate_classification_metrics(actual, predicted)

    assert metrics["Accuracy"] == pytest.approx(4 / 6)
    assert metrics["Precision"] == pytest.approx(2 / 3)
    assert metrics["Recall"] == pytest.approx(2 / 3)
    assert metrics["F1-score"] == pytest.approx(2 / 3)
    assert (metrics["TP"], metrics["TN"], metrics["FP"], metrics["FN"]) == (
        2,
        2,
        1,
        1,
    )


def test_confusion_matrix_is_fixed_2_by_2_with_expected_counts():
    matrix = calculate_confusion_matrix(
        [0, 0, 1, 1, 1, 0],
        [0, 1, 1, 0, 1, 0],
    )

    np.testing.assert_array_equal(matrix, [[2, 1], [1, 2]])
    assert matrix.shape == (2, 2)


def test_metrics_handle_undefined_positive_precision_with_zero_division():
    metrics = calculate_classification_metrics([0, 0], [0, 0])

    assert metrics["Accuracy"] == 1
    assert metrics["Precision"] == 0
    assert metrics["Recall"] == 0
    assert metrics["F1-score"] == 0


def test_evaluation_comparison_contains_all_models_and_consistent_metrics(
    evaluation_run, evaluation_report
):
    report = evaluation_report
    split = evaluation_run.split

    assert set(report.results) == set(MODEL_DISPLAY_NAMES)
    assert report.comparison["Model"].tolist() == [
        MODEL_DISPLAY_NAMES[name] for name in MODEL_DISPLAY_NAMES
    ]
    assert report.comparison.columns.tolist() == [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
    ]
    for model_name, result in report.results.items():
        assert result.test_sample_count == len(split.X_test)
        assert len(result.predictions) == len(split.X_test)
        tn, fp, fn, tp = result.confusion_matrix.ravel()
        assert (result.metrics["TN"], result.metrics["FP"]) == (tn, fp)
        assert (result.metrics["FN"], result.metrics["TP"]) == (fn, tp)
        row = report.comparison.loc[
            report.comparison["Model"] == MODEL_DISPLAY_NAMES[model_name]
        ].iloc[0]
        for metric in ("Accuracy", "Precision", "Recall", "F1-score"):
            assert row[metric] == pytest.approx(result.metrics[metric])


def test_all_models_are_evaluated_on_the_same_test_rows(evaluation_run, evaluation_report):
    report = evaluation_report
    expected_count = len(evaluation_run.split.X_test)

    assert {result.test_sample_count for result in report.results.values()} == {
        expected_count
    }


def test_evaluation_does_not_refit_models_or_mutate_test_split(
    evaluation_run, monkeypatch
):
    split = evaluation_run.split
    original_X_test = split.X_test.copy(deep=True)
    original_y_test = split.y_test.copy(deep=True)
    models = evaluation_run.models

    def reject_fit(*args, **kwargs):
        raise AssertionError("evaluation must not fit or refit a model")

    for pipeline in models.values():
        monkeypatch.setattr(pipeline, "fit", reject_fit)

    report = evaluate_models(models, split.X_test, split.y_test)

    assert len(report.results) == 3
    pd.testing.assert_frame_equal(split.X_test, original_X_test)
    pd.testing.assert_series_equal(split.y_test, original_y_test)


@pytest.mark.parametrize("model_name", ["decision_tree", "random_forest"])
def test_tree_importance_preserves_feature_names_and_valid_values(
    evaluation_run, model_name
):
    importance = extract_tree_feature_importance(
        evaluation_run.models[model_name], model_name
    )

    assert importance["Feature"].tolist() == list(
        importance.sort_values("Importance", ascending=False)["Feature"]
    )
    assert set(importance["Feature"]) == set(FEATURE_COLUMNS)
    assert np.isfinite(importance["Importance"]).all()
    assert (importance["Importance"] >= 0).all()


def test_logistic_coefficients_match_fitted_model_and_feature_names(evaluation_run):
    model = evaluation_run.models["logistic_regression"]
    coefficients = extract_logistic_regression_coefficients(model)
    fitted = model.named_steps["classifier"]
    observed = coefficients.set_index("Feature")["Coefficient"]

    assert set(observed.index) == set(FEATURE_COLUMNS)
    for feature, coefficient in zip(FEATURE_COLUMNS, fitted.coef_[0]):
        assert observed[feature] == pytest.approx(coefficient)
    assert np.allclose(
        coefficients["Absolute coefficient"],
        coefficients["Coefficient"].abs(),
    )


def test_best_model_selection_uses_highest_f1_and_stable_tie_order():
    comparison = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
            "Accuracy": [0.8, 0.7, 0.6],
            "Precision": [0.7, 0.6, 0.8],
            "Recall": [0.6, 0.8, 0.7],
            "F1-score": [0.64, 0.69, 0.75],
        }
    )

    assert select_best_model(comparison) == "Random Forest"
    comparison.loc[0, "F1-score"] = 0.75
    assert select_best_model(comparison) == "Logistic Regression"


def test_comparison_builder_rejects_missing_model(evaluation_report):
    incomplete = {
        name: result
        for name, result in evaluation_report.results.items()
        if name != "random_forest"
    }

    with pytest.raises(ValueError, match="exactly the three supported models"):
        build_comparison_table(incomplete)


def test_evaluation_rejects_invalid_labels_and_misaligned_rows(evaluation_run):
    split = evaluation_run.split
    with pytest.raises(ValueError, match="binary labels"):
        evaluate_models(
            evaluation_run.models,
            split.X_test,
            split.y_test.replace({1: 2}),
        )

    with pytest.raises(ValueError, match="aligned with X_test"):
        evaluate_models(
            evaluation_run.models,
            split.X_test,
            split.y_test.reset_index(drop=True),
        )


def test_evaluation_rejects_missing_models_and_unfitted_pipeline(evaluation_run):
    split = evaluation_run.split
    with pytest.raises(ValueError, match="Expected exactly the three fitted models"):
        evaluate_models(
            {"logistic_regression": evaluation_run.models["logistic_regression"]},
            split.X_test,
            split.y_test,
        )

    unfitted = build_logistic_regression_pipeline()
    with pytest.raises(ValueError, match="must be fitted"):
        evaluate_models(
            {
                "logistic_regression": unfitted,
                "decision_tree": evaluation_run.models["decision_tree"],
                "random_forest": evaluation_run.models["random_forest"],
            },
            split.X_test,
            split.y_test,
        )


def test_evaluation_rejects_incompatible_feature_columns(evaluation_run):
    split = evaluation_run.split
    invalid_features = split.X_test.drop(columns=["Sulfate"])

    with pytest.raises(ValueError, match="missing: Sulfate"):
        evaluate_models(evaluation_run.models, invalid_features, split.y_test)


def test_evaluation_artifacts_are_saved(evaluation_run, evaluation_report, tmp_path):
    artifacts = save_evaluation_artifacts(
        evaluation_report, evaluation_run.models, tmp_path
    )

    assert len(artifacts) == 8
    assert artifacts["comparison_csv"].is_file()
    saved_comparison = pd.read_csv(artifacts["comparison_csv"])
    pd.testing.assert_frame_equal(
        saved_comparison,
        evaluation_report.comparison,
        check_dtype=False,
        check_exact=False,
        rtol=1e-14,
    )
    assert all(
        path.is_file() and path.stat().st_size > 0
        for key, path in artifacts.items()
        if key != "comparison_csv"
    )
