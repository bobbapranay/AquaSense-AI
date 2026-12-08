import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from src.feature_analysis import analyze_features, save_feature_analysis_figures
from src.preprocessing import (
    MODEL_NAMES,
    create_preprocessing_pipelines,
    fit_preprocessor_on_training,
    load_and_validate_dataset,
    preprocess_train_test_split,
    preprocessing_metadata,
    separate_features_target,
    split_dataset,
    split_metadata,
    transform_with_fitted_preprocessor,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    row_count = 100
    values = {
        column: np.arange(row_count, dtype=float) + index
        for index, column in enumerate(FEATURE_COLUMNS)
    }
    values["ph"][::11] = np.nan
    values["Sulfate"][::13] = np.nan
    values[TARGET_COLUMN] = [0] * 61 + [1] * 39
    return pd.DataFrame(values)


def test_feature_target_separation(sample_data):
    features, target = separate_features_target(sample_data)

    assert features.columns.tolist() == list(FEATURE_COLUMNS)
    assert target.name == TARGET_COLUMN
    assert features.index.equals(sample_data.index)
    assert target.index.equals(sample_data.index)


def test_stratified_split_dimensions_and_indices(sample_data):
    split = split_dataset(sample_data)
    metadata = split_metadata(split)

    assert split.X_train.shape == (80, len(FEATURE_COLUMNS))
    assert split.X_test.shape == (20, len(FEATURE_COLUMNS))
    assert metadata["indices_disjoint"]
    assert metadata["overlapping_index_count"] == 0
    assert metadata["both_classes_in_training"]
    assert metadata["both_classes_in_testing"]
    assert metadata["training_target"]["percentages"] == {0: 61.25, 1: 38.75}
    assert metadata["testing_target"]["percentages"] == {0: 60.0, 1: 40.0}


def test_split_is_reproducible(sample_data):
    first = split_dataset(sample_data)
    second = split_dataset(sample_data)

    assert first.X_train.index.equals(second.X_train.index)
    assert first.X_test.index.equals(second.X_test.index)
    pd.testing.assert_series_equal(first.y_train, second.y_train)


def test_split_rejects_dataset_with_only_one_class(sample_data):
    sample_data[TARGET_COLUMN] = 0

    with pytest.raises(ValueError, match="both Potability classes"):
        split_dataset(sample_data)


@pytest.mark.parametrize("invalid_label", [2, np.nan])
def test_feature_target_separation_rejects_invalid_target(sample_data, invalid_label):
    sample_data.loc[0, TARGET_COLUMN] = invalid_label

    with pytest.raises(ValueError, match="Potability"):
        separate_features_target(sample_data)


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset not found"):
        load_and_validate_dataset(tmp_path / "missing.csv")


def test_project_dataset_loads_through_existing_loader():
    dataset = load_and_validate_dataset()

    assert dataset.shape == (3276, 10)


def test_imputation_is_fitted_only_on_training_features():
    train = pd.DataFrame(
        {
            column: [1.0, 3.0, np.nan, 7.0]
            for column in FEATURE_COLUMNS
        }
    )
    test = pd.DataFrame({column: [1000.0, 1001.0] for column in FEATURE_COLUMNS})
    pipeline = create_preprocessing_pipelines()["decision_tree"]

    transformed_train = fit_preprocessor_on_training(pipeline, train)
    transformed_test = transform_with_fitted_preprocessor(pipeline, test)
    metadata = preprocessing_metadata(pipeline, training_rows=len(train))
    imputer = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    assert transformed_train.shape == (4, len(FEATURE_COLUMNS))
    assert transformed_test.shape == (2, len(FEATURE_COLUMNS))
    assert not np.isnan(transformed_train).any()
    assert not np.isnan(transformed_test).any()
    np.testing.assert_allclose(imputer.statistics_, np.full(len(FEATURE_COLUMNS), 3.0))
    assert metadata["training_rows_used_to_fit"] == len(train)
    assert metadata["imputer_statistics"]["ph"] == 3.0
    assert imputer.statistics_[0] != np.median([1.0, 3.0, 7.0, 1000.0, 1001.0])


def test_transform_requires_a_fitted_preprocessor():
    pipeline = create_preprocessing_pipelines()["decision_tree"]
    features = pd.DataFrame({column: [1.0] for column in FEATURE_COLUMNS})

    with pytest.raises(NotFittedError):
        transform_with_fitted_preprocessor(pipeline, features)


def test_model_preprocessing_pipelines_and_scaling():
    pipelines = create_preprocessing_pipelines()
    assert set(pipelines) == set(MODEL_NAMES)
    for pipeline in pipelines.values():
        numeric_pipeline = pipeline.named_steps["preprocessor"].transformers[0][1]
        imputer = numeric_pipeline.named_steps["imputer"]
        assert isinstance(imputer, SimpleImputer)
        assert imputer.strategy == "median"

    logistic_steps = (
        pipelines["logistic_regression"]
        .named_steps["preprocessor"]
        .transformers[0][1]
        .steps
    )
    assert isinstance(logistic_steps[-1][1], StandardScaler)
    for model_name in ("decision_tree", "random_forest"):
        tree_steps = (
            pipelines[model_name]
            .named_steps["preprocessor"]
            .transformers[0][1]
            .steps
        )
        assert [name for name, _ in tree_steps] == ["imputer"]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_preprocessed_split_uses_fitted_training_pipeline(sample_data, model_name):
    split = split_dataset(sample_data)

    transformed = preprocess_train_test_split(split, model_name)

    assert transformed.X_train.shape == (80, len(FEATURE_COLUMNS))
    assert transformed.X_test.shape == (20, len(FEATURE_COLUMNS))
    assert transformed.metadata["training_rows_used_to_fit"] == 80
    assert not np.isnan(transformed.X_train).any()
    assert not np.isnan(transformed.X_test).any()


def test_logistic_regression_features_are_standard_scaled(sample_data):
    split = split_dataset(sample_data)
    transformed = preprocess_train_test_split(split, "logistic_regression")

    np.testing.assert_allclose(transformed.X_train.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(transformed.X_train.std(axis=0), 1.0, atol=1e-10)
    assert transformed.metadata["scaling"] == "StandardScaler"


def test_feature_analysis_statistics_correlations_and_figures(sample_data, tmp_path):
    sample_data["Solids"] = sample_data["Hardness"] * 10
    analysis = analyze_features(sample_data, correlation_threshold=0.99)
    figures = save_feature_analysis_figures(sample_data, tmp_path)

    assert {"mean", "median", "std", "min", "max", "range",
            "correlation_with_potability", "potable_minus_non_potable_mean"}.issubset(
                analysis.summary.columns
            )
    assert not analysis.highly_correlated_pairs.empty
    assert ((analysis.highly_correlated_pairs["correlation"].abs()) >= 0.99).all()
    assert len(figures) == 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures.values())
