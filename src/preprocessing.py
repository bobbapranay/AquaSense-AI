"""Leakage-safe dataset splitting and model-specific preprocessing pipelines."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
    validate_required_columns,
    validate_target_column,
)

ModelName = Literal["logistic_regression", "decision_tree", "random_forest"]
MODEL_NAMES: tuple[ModelName, ...] = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
)


@dataclass(frozen=True)
class DatasetSplit:
    """Original-index-preserving training and testing partitions."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class PreprocessedSplit:
    """Transformed train/test arrays and their fitted preprocessing pipeline."""

    pipeline: Pipeline
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_test: pd.Series
    metadata: dict[str, object]


def load_and_validate_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load through the existing project loader and its schema/target checks."""
    return load_dataset(path)


def separate_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate a dataset and return numeric features and the Potability target."""
    validate_required_columns(data.columns)
    validate_target_column(data)
    non_numeric = [
        column
        for column in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric:
        raise ValueError(
            f"Water quality features must be numeric: {', '.join(non_numeric)}"
        )

    features = data.loc[:, list(FEATURE_COLUMNS)].copy()
    target = data[TARGET_COLUMN].copy()
    return features, target


def split_dataset(
    data: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> DatasetSplit:
    """Create a reproducible stratified split while retaining source indices."""
    if not data.index.is_unique:
        raise ValueError("Dataset index must be unique to verify split separation")

    features, target = separate_features_target(data)
    if set(target.unique()) != {0, 1}:
        raise ValueError("Dataset must contain both Potability classes 0 and 1")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    split = DatasetSplit(X_train, X_test, y_train, y_test)
    if not split_metadata(split)["indices_disjoint"]:
        raise RuntimeError("Training and testing partitions contain overlapping indices")
    return split


def split_metadata(split: DatasetSplit) -> dict[str, object]:
    """Summarize partition sizes, class counts, and index separation."""
    overlap = split.X_train.index.intersection(split.X_test.index)

    def class_summary(target: pd.Series) -> dict[str, dict[int, float]]:
        counts = target.value_counts().sort_index()
        percentages = target.value_counts(normalize=True).sort_index().mul(100)
        return {
            "counts": {int(key): int(value) for key, value in counts.items()},
            "percentages": {
                int(key): round(float(value), 2)
                for key, value in percentages.items()
            },
        }

    return {
        "training_samples": len(split.X_train),
        "testing_samples": len(split.X_test),
        "feature_count": split.X_train.shape[1],
        "training_target": class_summary(split.y_train),
        "testing_target": class_summary(split.y_test),
        "indices_disjoint": overlap.empty,
        "overlapping_index_count": len(overlap),
        "both_classes_in_training": set(split.y_train.unique()) == {0, 1},
        "both_classes_in_testing": set(split.y_test.unique()) == {0, 1},
    }


def create_preprocessing_pipeline(
    model_name: ModelName,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> Pipeline:
    """Build a median-imputation pipeline, scaling only for Logistic Regression."""
    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model name '{model_name}'. Choose one of: "
            f"{', '.join(MODEL_NAMES)}"
        )
    if len(feature_columns) == 0:
        raise ValueError("At least one feature column is required")

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if model_name == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(feature_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("preprocessor", transformer)])


def create_preprocessing_pipelines(
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> dict[ModelName, Pipeline]:
    """Create the three requested model-compatible preprocessing pipelines."""
    return {
        model_name: create_preprocessing_pipeline(model_name, feature_columns)
        for model_name in MODEL_NAMES
    }


def fit_preprocessor_on_training(
    pipeline: Pipeline, X_train: pd.DataFrame
) -> np.ndarray:
    """Fit a preprocessing pipeline exclusively on training features."""
    if X_train.empty:
        raise ValueError("Training features must contain at least one row")
    pipeline.fit(X_train)
    return pipeline.transform(X_train)


def transform_with_fitted_preprocessor(
    pipeline: Pipeline, features: pd.DataFrame
) -> np.ndarray:
    """Transform features without refitting the already-fitted pipeline."""
    check_is_fitted(pipeline)
    return pipeline.transform(features)


def preprocessing_metadata(
    pipeline: Pipeline, training_rows: int
) -> dict[str, object]:
    """Return learned imputation statistics and transformation configuration."""
    check_is_fitted(pipeline)
    transformer = pipeline.named_steps["preprocessor"]
    numeric_pipeline = transformer.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]
    feature_names = list(transformer.get_feature_names_out())
    scaler = numeric_pipeline.named_steps.get("scaler")

    return {
        "training_rows_used_to_fit": training_rows,
        "imputation_strategy": imputer.strategy,
        "imputer_statistics": dict(zip(feature_names, imputer.statistics_.tolist())),
        "scaling": "StandardScaler" if scaler is not None else "none",
        "feature_names": feature_names,
    }


def preprocess_train_test_split(
    split: DatasetSplit, model_name: ModelName, pipeline: Pipeline | None = None
) -> PreprocessedSplit:
    """Fit on training features, then transform both partitions with that fit."""
    if pipeline is None:
        pipeline = create_preprocessing_pipeline(
            model_name, feature_columns=split.X_train.columns
        )
    X_train = fit_preprocessor_on_training(pipeline, split.X_train)
    X_test = transform_with_fitted_preprocessor(pipeline, split.X_test)
    metadata = preprocessing_metadata(pipeline, training_rows=len(split.X_train))
    return PreprocessedSplit(
        pipeline=pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=split.y_train,
        y_test=split.y_test,
        metadata=metadata,
    )
