"""Descriptive feature analysis and report-ready visualizations."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_required_columns,
    validate_target_column,
)
from src.visualization import (
    plot_correlation_heatmap,
    plot_feature_comparison,
    plot_feature_distributions,
)

DEFAULT_FIGURE_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"


@dataclass(frozen=True)
class FeatureAnalysis:
    """Descriptive feature statistics, correlations, and high-correlation pairs."""

    summary: pd.DataFrame
    correlations: pd.DataFrame
    highly_correlated_pairs: pd.DataFrame


def analyze_features(
    data: pd.DataFrame, correlation_threshold: float = 0.90
) -> FeatureAnalysis:
    """Summarize measurement distributions and associations with Potability."""
    if not 0 < correlation_threshold <= 1:
        raise ValueError("correlation_threshold must be greater than 0 and at most 1")
    validate_required_columns(data.columns)
    validate_target_column(data)

    features = data.loc[:, list(FEATURE_COLUMNS)]
    numeric_features = features.select_dtypes(include="number")
    if numeric_features.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError("All water quality feature columns must be numeric")

    summary = numeric_features.describe().T.loc[
        :, ["count", "mean", "std", "min", "max"]
    ]
    summary = summary.rename(columns={"count": "observed_count"})
    summary["median"] = numeric_features.median()
    summary["range"] = summary["max"] - summary["min"]
    summary["correlation_with_potability"] = numeric_features.corrwith(
        data[TARGET_COLUMN]
    )
    group_means = (
        data.groupby(TARGET_COLUMN)[list(FEATURE_COLUMNS)]
        .mean()
        .reindex([0, 1])
        .T
    )
    summary["non_potable_mean"] = group_means[0]
    summary["potable_mean"] = group_means[1]
    summary["potable_minus_non_potable_mean"] = (
        summary["potable_mean"] - summary["non_potable_mean"]
    )

    correlations = numeric_features.corr()
    pairs: list[dict[str, object]] = []
    for left_index, left in enumerate(FEATURE_COLUMNS):
        for right in FEATURE_COLUMNS[left_index + 1 :]:
            value = correlations.loc[left, right]
            if pd.notna(value) and abs(value) >= correlation_threshold:
                pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "correlation": float(value),
                    }
                )
    high_correlation_pairs = pd.DataFrame(
        pairs, columns=["feature_a", "feature_b", "correlation"]
    )

    return FeatureAnalysis(
        summary=summary,
        correlations=correlations,
        highly_correlated_pairs=high_correlation_pairs,
    )


def save_feature_analysis_figures(
    data: pd.DataFrame, output_dir: str | Path = DEFAULT_FIGURE_DIR
) -> dict[str, Path]:
    """Save feature distributions, correlations, and target comparisons."""
    figure_dir = Path(output_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    plots = {
        "feature_distributions": plot_feature_distributions(data, FEATURE_COLUMNS)[0],
        "feature_correlations": plot_correlation_heatmap(data)[0],
        "potability_comparison": plot_feature_comparison(
            data, feature_columns=FEATURE_COLUMNS
        )[0],
    }
    saved: dict[str, Path] = {}
    for name, figure in plots.items():
        path = figure_dir / f"phase3_{name}.png"
        try:
            figure.savefig(path, dpi=150, bbox_inches="tight")
        finally:
            plt.close(figure)
        saved[name] = path
    return saved
