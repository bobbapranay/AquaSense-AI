import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from src.visualization import (
    plot_correlation_heatmap,
    plot_feature_comparison,
    plot_feature_distributions,
    plot_missing_values,
    plot_outlier_boxplots,
    plot_target_distribution,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    values = {
        column: [1.0, 2.0, 3.0, 4.0]
        for column in FEATURE_COLUMNS
    }
    values["ph"] = [7.0, None, 6.5, 8.0]
    values[TARGET_COLUMN] = [0, 1, 0, 1]
    return pd.DataFrame(values)


def test_visualizations_generate_saveable_figures(tmp_path, sample_data):
    plots = [
        plot_missing_values(sample_data),
        plot_target_distribution(sample_data),
        plot_feature_distributions(sample_data),
        plot_correlation_heatmap(sample_data),
        plot_feature_comparison(sample_data),
        plot_outlier_boxplots(sample_data),
    ]

    for index, (figure, _) in enumerate(plots):
        output = tmp_path / f"plot-{index}.png"
        figure.savefig(output)
        assert output.is_file()
        assert output.stat().st_size > 0
        plt.close(figure)


def test_feature_visualization_rejects_unknown_column(sample_data):
    with pytest.raises(ValueError, match="unknown"):
        plot_feature_distributions(sample_data, ["unknown"])
