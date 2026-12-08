"""Reusable exploratory visualizations for water quality data."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.data_loader import TARGET_COLUMN


def _validate_columns(data: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"Dataframe is missing required columns: {', '.join(missing)}")


def _get_features(
    data: pd.DataFrame, feature_columns: Sequence[str] | None = None
) -> list[str]:
    if feature_columns is None:
        features = data.select_dtypes(include="number").columns.tolist()
        features = [column for column in features if column != TARGET_COLUMN]
    else:
        features = list(feature_columns)

    if not features:
        raise ValueError("At least one numerical feature is required")
    _validate_columns(data, features)
    non_numeric = [column for column in features if not pd.api.types.is_numeric_dtype(data[column])]
    if non_numeric:
        raise ValueError(f"Features must be numeric: {', '.join(non_numeric)}")
    return features


def _make_grid(count: int, columns: int = 3) -> tuple[Figure, np.ndarray]:
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.8 * rows))
    return figure, np.asarray(axes).reshape(-1)


def _hide_unused_axes(axes: np.ndarray, used: int) -> None:
    for axis in axes[used:]:
        axis.set_visible(False)


def plot_missing_values(data: pd.DataFrame) -> tuple[Figure, Axes]:
    """Plot missing-value percentages by column."""
    missing_percent = data.isna().mean().mul(100).sort_values(ascending=False)
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(x=missing_percent.index, y=missing_percent.values, color="steelblue", ax=axis)
    axis.set(title="Missing Values by Feature", xlabel="Column", ylabel="Missing values (%)")
    axis.tick_params(axis="x", rotation=45)
    if missing_percent.eq(0).all():
        axis.text(0.5, 0.9, "No missing values", transform=axis.transAxes, ha="center")
    figure.tight_layout()
    return figure, axis


def plot_target_distribution(
    data: pd.DataFrame, target: str = TARGET_COLUMN
) -> tuple[Figure, np.ndarray]:
    """Plot target counts and percentage distribution."""
    _validate_columns(data, [target])
    counts = data[target].value_counts(dropna=False).sort_index()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.countplot(data=data, x=target, order=counts.index.tolist(), color="steelblue", ax=axes[0])
    axes[0].set(title=f"{target} Counts", xlabel=target, ylabel="Samples")
    axes[1].pie(
        counts.values,
        labels=[str(label) for label in counts.index],
        autopct="%1.1f%%",
        startangle=90,
    )
    axes[1].set_title(f"{target} Percentage")
    figure.tight_layout()
    return figure, axes


def plot_feature_distributions(
    data: pd.DataFrame, feature_columns: Sequence[str] | None = None
) -> tuple[Figure, np.ndarray]:
    """Plot histograms with density curves for numerical features."""
    features = _get_features(data, feature_columns)
    figure, axes = _make_grid(len(features))
    for axis, feature in zip(axes, features):
        sns.histplot(data=data, x=feature, kde=True, ax=axis)
        axis.set_title(f"{feature} Distribution")
    _hide_unused_axes(axes, len(features))
    figure.tight_layout()
    return figure, axes


def plot_correlation_heatmap(data: pd.DataFrame) -> tuple[Figure, Axes]:
    """Plot correlations among numeric columns, including Potability if present."""
    numeric_data = data.select_dtypes(include="number")
    if numeric_data.empty:
        raise ValueError("At least one numerical column is required for correlation analysis")
    correlation = numeric_data.corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        ax=axis,
    )
    axis.set_title("Correlation of Numerical Features")
    figure.tight_layout()
    return figure, axis


def plot_feature_comparison(
    data: pd.DataFrame,
    target: str = TARGET_COLUMN,
    feature_columns: Sequence[str] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Compare feature distributions across target classes using box plots."""
    _validate_columns(data, [target])
    features = _get_features(data, feature_columns)
    figure, axes = _make_grid(len(features))
    for axis, feature in zip(axes, features):
        sns.boxplot(data=data, x=target, y=feature, ax=axis, color="lightblue")
        axis.set_title(f"{feature} by {target}")
        axis.set_xlabel(target)
    _hide_unused_axes(axes, len(features))
    figure.tight_layout()
    return figure, axes


def plot_outlier_boxplots(
    data: pd.DataFrame, feature_columns: Sequence[str] | None = None
) -> tuple[Figure, np.ndarray]:
    """Plot ungrouped feature box plots for visual outlier investigation."""
    features = _get_features(data, feature_columns)
    figure, axes = _make_grid(len(features))
    for axis, feature in zip(axes, features):
        sns.boxplot(data=data, x=feature, ax=axis, color="lightcoral")
        axis.set_title(f"{feature} Potential Outliers")
    _hide_unused_axes(axes, len(features))
    figure.tight_layout()
    return figure, axes
