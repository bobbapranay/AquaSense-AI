"""Reusable, training-partition-only classifier construction and fitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import FEATURE_COLUMNS
from src.preprocessing import (
    DatasetSplit,
    ModelName,
    load_and_validate_dataset,
    split_dataset,
)
from src.preprocessing import create_preprocessing_pipeline

Classifier: TypeAlias = (
    LogisticRegression | DecisionTreeClassifier | RandomForestClassifier
)


@dataclass(frozen=True)
class TrainingRun:
    """Fitted model pipelines and the untouched held-out split for later phases."""

    split: DatasetSplit
    models: dict[ModelName, Pipeline]


def _assemble_pipeline(model_name: ModelName, classifier: Classifier) -> Pipeline:
    """Combine a Phase 3 preprocessor and classifier into one sklearn pipeline."""
    preprocessor = create_preprocessing_pipeline(
        model_name, feature_columns=FEATURE_COLUMNS
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", classifier),
        ]
    )


def build_logistic_regression_pipeline() -> Pipeline:
    """Build scaled median-imputation preprocessing and Logistic Regression."""
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    return _assemble_pipeline("logistic_regression", classifier)


def build_decision_tree_pipeline() -> Pipeline:
    """Build median-imputation preprocessing and a reproducible baseline tree."""
    classifier = DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
    )
    return _assemble_pipeline("decision_tree", classifier)


def build_random_forest_pipeline() -> Pipeline:
    """Build median-imputation preprocessing and a 100-tree Random Forest."""
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    return _assemble_pipeline("random_forest", classifier)


def build_model_pipelines() -> dict[ModelName, Pipeline]:
    """Construct independent, unfitted pipelines for the three baseline models."""
    return {
        "logistic_regression": build_logistic_regression_pipeline(),
        "decision_tree": build_decision_tree_pipeline(),
        "random_forest": build_random_forest_pipeline(),
    }


def fit_model_pipeline(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Fit a complete model pipeline on validated training rows only."""
    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != [
        "preprocessing",
        "classifier",
    ]:
        raise ValueError(
            "pipeline must contain Phase 3 preprocessing and a classifier step"
        )
    if not isinstance(X_train, pd.DataFrame) or not isinstance(y_train, pd.Series):
        raise ValueError("X_train must be a pandas DataFrame and y_train a Series")
    if X_train.empty:
        raise ValueError("Training data must contain at least one row")
    if not X_train.columns.is_unique:
        raise ValueError("Training feature names must be unique")
    missing_features = [name for name in FEATURE_COLUMNS if name not in X_train]
    extra_features = [name for name in X_train if name not in FEATURE_COLUMNS]
    if missing_features or extra_features:
        details = []
        if missing_features:
            details.append(f"missing: {', '.join(missing_features)}")
        if extra_features:
            details.append(f"unexpected: {', '.join(extra_features)}")
        raise ValueError(f"Training feature columns are incompatible ({'; '.join(details)})")
    non_numeric = [
        name
        for name in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(X_train[name])
    ]
    if non_numeric:
        raise ValueError(
            f"Training features must be numeric: {', '.join(non_numeric)}"
        )
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train and y_train must have identical row indices")
    if y_train.isna().any() or not y_train.isin((0, 1)).all():
        raise ValueError("y_train must contain only non-missing binary labels 0 and 1")
    if set(y_train.unique()) != {0, 1}:
        raise ValueError("y_train must contain both binary classes 0 and 1")

    pipeline.fit(X_train, y_train)
    return pipeline


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Fit Logistic Regression and its preprocessing using training data only."""
    return fit_model_pipeline(
        build_logistic_regression_pipeline(), X_train, y_train
    )


def train_decision_tree(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit the Decision Tree pipeline using training data only."""
    return fit_model_pipeline(build_decision_tree_pipeline(), X_train, y_train)


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit the Random Forest pipeline using training data only."""
    return fit_model_pipeline(build_random_forest_pipeline(), X_train, y_train)


def train_models_on_split(split: DatasetSplit) -> TrainingRun:
    """Fit all three pipelines using only the training partition in ``split``."""
    models: dict[ModelName, Pipeline] = {
        "logistic_regression": train_logistic_regression(
            split.X_train, split.y_train
        ),
        "decision_tree": train_decision_tree(split.X_train, split.y_train),
        "random_forest": train_random_forest(split.X_train, split.y_train),
    }
    return TrainingRun(split=split, models=models)


def train_all_models(
    data_path: str | Path | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
) -> TrainingRun:
    """Load, stratify, and fit all models without using the held-out test rows."""
    data = load_and_validate_dataset(data_path)
    split = split_dataset(data, test_size=test_size, random_state=random_state)
    return train_models_on_split(split)
