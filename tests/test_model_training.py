import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import src.model_training as model_training
from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from src.model_training import (
    build_decision_tree_pipeline,
    build_logistic_regression_pipeline,
    build_model_pipelines,
    build_random_forest_pipeline,
    fit_model_pipeline,
    train_all_models,
    train_decision_tree,
    train_logistic_regression,
    train_models_on_split,
    train_random_forest,
)
from src.preprocessing import split_dataset


@pytest.fixture
def sample_data() -> pd.DataFrame:
    row_count = 100
    values = {
        column: np.arange(row_count, dtype=float) + offset
        for offset, column in enumerate(FEATURE_COLUMNS)
    }
    values["ph"][::12] = np.nan
    values["Sulfate"][::15] = np.nan
    values[TARGET_COLUMN] = [0] * 61 + [1] * 39
    return pd.DataFrame(values)


def _classifier(pipeline: Pipeline):
    return pipeline.named_steps["classifier"]


def _numeric_preprocessing_steps(pipeline: Pipeline):
    preprocessor = pipeline.named_steps["preprocessing"]
    column_transformer = preprocessor.named_steps["preprocessor"]
    return column_transformer.transformers[0][1].steps


def test_model_builders_return_complete_pipelines():
    pipelines = build_model_pipelines()

    assert set(pipelines) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    for pipeline in pipelines.values():
        assert isinstance(pipeline, Pipeline)
        assert list(pipeline.named_steps) == ["preprocessing", "classifier"]
        assert [name for name, _ in _numeric_preprocessing_steps(pipeline)][0] == "imputer"

    assert isinstance(_classifier(build_logistic_regression_pipeline()), LogisticRegression)
    assert isinstance(_classifier(build_decision_tree_pipeline()), DecisionTreeClassifier)
    assert isinstance(_classifier(build_random_forest_pipeline()), RandomForestClassifier)


def test_model_baseline_parameters_and_preprocessing():
    logistic = build_logistic_regression_pipeline()
    tree = build_decision_tree_pipeline()
    forest = build_random_forest_pipeline()

    assert _classifier(logistic).max_iter == 1000
    assert _classifier(logistic).random_state == 42
    assert [name for name, _ in _numeric_preprocessing_steps(logistic)] == [
        "imputer",
        "scaler",
    ]
    assert _classifier(tree).random_state == 42
    assert _classifier(tree).max_depth == 8
    assert [name for name, _ in _numeric_preprocessing_steps(tree)] == ["imputer"]
    assert _classifier(forest).random_state == 42
    assert _classifier(forest).n_estimators == 100
    assert [name for name, _ in _numeric_preprocessing_steps(forest)] == ["imputer"]


@pytest.mark.parametrize(
    ("trainer", "classifier_type"),
    [
        (train_logistic_regression, LogisticRegression),
        (train_decision_tree, DecisionTreeClassifier),
        (train_random_forest, RandomForestClassifier),
    ],
)
def test_individual_trainers_fit_synthetic_binary_data(
    sample_data, trainer, classifier_type
):
    split = split_dataset(sample_data)

    fitted = trainer(split.X_train, split.y_train)

    classifier = _classifier(fitted)
    assert isinstance(classifier, classifier_type)
    assert set(classifier.classes_) == {0, 1}
    assert classifier.n_features_in_ == len(FEATURE_COLUMNS)


def test_training_workflow_fits_only_training_rows(sample_data, monkeypatch):
    split = split_dataset(sample_data)
    original_fit = model_training.fit_model_pipeline
    fit_indices = []

    def record_training_rows(pipeline, X_train, y_train):
        fit_indices.append(X_train.index.copy())
        assert X_train.index.equals(y_train.index)
        return original_fit(pipeline, X_train, y_train)

    monkeypatch.setattr(model_training, "fit_model_pipeline", record_training_rows)

    result = train_models_on_split(split)

    assert set(result.models) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    assert len(fit_indices) == 3
    for indices in fit_indices:
        assert indices.equals(split.X_train.index)
        assert indices.intersection(split.X_test.index).empty
    assert result.split is split
    for pipeline in result.models.values():
        assert set(_classifier(pipeline).classes_) == {0, 1}
        imputer = (
            pipeline.named_steps["preprocessing"]
            .named_steps["preprocessor"]
            .named_transformers_["numeric"]
            .named_steps["imputer"]
        )
        np.testing.assert_allclose(
            imputer.statistics_, split.X_train.median().to_numpy()
        )


def test_training_workflow_loads_and_splits_dataset(tmp_path, sample_data):
    csv_path = tmp_path / "water.csv"
    sample_data.to_csv(csv_path, index=False)

    result = train_all_models(csv_path)

    assert result.split.X_train.shape == (80, len(FEATURE_COLUMNS))
    assert result.split.X_test.shape == (20, len(FEATURE_COLUMNS))
    assert set(result.models) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }
    assert all(set(_classifier(pipeline).classes_) == {0, 1} for pipeline in result.models.values())


def test_fitted_pipelines_transform_held_out_features_without_missing_values(sample_data):
    result = train_all_models_from_split(sample_data)

    for pipeline in result.models.values():
        transformer = pipeline.named_steps["preprocessing"]
        transformed = transformer.transform(result.split.X_test)
        assert transformed.shape == (len(result.split.X_test), len(FEATURE_COLUMNS))
        assert not np.isnan(transformed).any()


def train_all_models_from_split(data: pd.DataFrame):
    return train_models_on_split(split_dataset(data))


@pytest.mark.parametrize(
    ("trainer", "attribute"),
    [
        (train_logistic_regression, "coef_"),
        (train_decision_tree, "tree_"),
        (train_random_forest, "estimators_"),
    ],
)
def test_repeated_training_with_fixed_random_state_is_reproducible(
    sample_data, trainer, attribute
):
    split = split_dataset(sample_data)

    first = _classifier(trainer(split.X_train, split.y_train))
    second = _classifier(trainer(split.X_train, split.y_train))

    if attribute == "coef_":
        np.testing.assert_array_equal(getattr(first, attribute), getattr(second, attribute))
    elif attribute == "tree_":
        np.testing.assert_array_equal(first.tree_.threshold, second.tree_.threshold)
        np.testing.assert_array_equal(first.tree_.feature, second.tree_.feature)
    else:
        for first_tree, second_tree in zip(first.estimators_, second.estimators_):
            np.testing.assert_array_equal(
                first_tree.tree_.threshold, second_tree.tree_.threshold
            )


def test_incompatible_training_input_is_reported(sample_data):
    split = split_dataset(sample_data)
    pipeline = build_logistic_regression_pipeline()
    incomplete = split.X_train.drop(columns=["Sulfate"])

    with pytest.raises(ValueError, match="missing: Sulfate"):
        fit_model_pipeline(pipeline, incomplete, split.y_train)


def test_incomplete_model_pipeline_is_reported(sample_data):
    split = split_dataset(sample_data)
    incomplete_pipeline = Pipeline(
        steps=[("classifier", LogisticRegression(random_state=42))]
    )

    with pytest.raises(ValueError, match="Phase 3 preprocessing"):
        fit_model_pipeline(
            incomplete_pipeline,
            split.X_train,
            split.y_train,
        )


def test_misaligned_training_target_is_reported(sample_data):
    split = split_dataset(sample_data)
    misaligned_target = split.y_train.reset_index(drop=True)

    with pytest.raises(ValueError, match="identical row indices"):
        fit_model_pipeline(
            build_logistic_regression_pipeline(),
            split.X_train,
            misaligned_target,
        )


def test_invalid_training_target_is_reported(sample_data):
    split = split_dataset(sample_data)
    invalid_target = split.y_train.copy()
    invalid_target.iloc[0] = 2

    with pytest.raises(ValueError, match="binary labels"):
        fit_model_pipeline(
            build_logistic_regression_pipeline(), split.X_train, invalid_target
        )


def test_unsupported_model_pipeline_is_reported():
    with pytest.raises(ValueError, match="Unsupported model name"):
        model_training._assemble_pipeline("unsupported", LogisticRegression())


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset not found"):
        train_all_models(tmp_path / "missing.csv")
