"""Streamlit frontend for the AquaSense prediction backend."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.helpers import (
    append_prediction_history,
    clear_prediction_history,
    get_prediction_history,
    prediction_csv_bytes,
    predict_batch_csv,
)
from src.data_loader import FEATURE_COLUMNS
from src.prediction import MODEL_NAME, PredictionResult, load_saved_model, predict_single_sample
from src.preprocessing import load_and_validate_dataset
from src.visualization import (
    plot_correlation_heatmap,
    plot_feature_comparison,
    plot_feature_distributions,
    plot_target_distribution,
)

DISCLAIMER = (
    "Predictions are educational model estimates only. They are not laboratory "
    "results, a safety certification, or proof that water is safe to drink."
)
NAVIGATION = (
    "Overview",
    "Single prediction",
    "Batch CSV prediction",
    "Explore dataset",
    "Prediction history",
)


@st.cache_resource
def get_model():
    """Load the selected fitted pipeline once per Streamlit process."""
    return load_saved_model()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    """Load the validated source data once per Streamlit cache lifetime."""
    return load_and_validate_dataset()


def _show_figure(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def _record_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _render_header() -> None:
    st.title("AquaSense AI")
    st.caption("Water quality prediction and analysis")
    st.info(DISCLAIMER)


def _render_overview() -> None:
    st.subheader("Dashboard overview")
    st.write(
        "Explore the project dataset and request educational predictions from "
        "the selected Random Forest baseline."
    )
    try:
        dataset = get_dataset()
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the project dataset: {exc}")
        return

    sample_count, column_count = dataset.shape
    metric_columns = st.columns(3)
    metric_columns[0].metric("Dataset samples", f"{sample_count:,}")
    metric_columns[1].metric("Water-quality features", len(FEATURE_COLUMNS))
    metric_columns[2].metric("Selected model", MODEL_NAME)

    try:
        get_model()
        st.success("The saved prediction model is available.")
    except (OSError, ImportError, ValueError) as exc:
        st.warning(f"The prediction model could not be loaded: {exc}")

    st.markdown(
        "The source dataset contains **9 water-quality features** and a "
        "**Potability** label. Missing supported feature values are imputed by "
        "the fitted model pipeline."
    )
    st.caption(f"Dataset shape: {sample_count:,} rows × {column_count} columns.")
    with st.expander("About prediction estimates"):
        st.write(DISCLAIMER)
        st.write(
            "Model-estimated probabilities describe this fitted classifier's "
            "outputs. They are not guaranteed confidence values and cannot "
            "replace laboratory testing or applicable regulatory guidance."
        )


def _render_single_prediction() -> None:
    st.subheader("Single-sample prediction")
    st.caption(
        "Enter the nine features in their dataset units. Leave a field blank to "
        "use the model pipeline's fitted median imputation."
    )
    submitted_values: dict[str, float | None] = {}
    with st.form("single_prediction_form"):
        columns = st.columns(3)
        for index, feature in enumerate(FEATURE_COLUMNS):
            with columns[index % len(columns)]:
                submitted_values[feature] = st.number_input(
                    feature,
                    value=None,
                    step=0.1,
                    format="%.4f",
                    placeholder="Optional; median imputed",
                    key=f"single_{feature}",
                )
        submitted = st.form_submit_button("Predict sample", type="primary")

    if not submitted:
        return
    try:
        model = get_model()
        result = predict_single_sample(model, submitted_values)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Could not generate the prediction: {exc}")
        return

    _display_single_result(result)
    append_prediction_history(
        st.session_state,
        {
            "timestamp": _record_timestamp(),
            "source": "Single sample",
            "sample_count": 1,
            "summary": result.predicted_label,
            "input": submitted_values,
            "model_estimated_probabilities": result.model_estimated_probabilities,
        },
    )


def _display_single_result(result: PredictionResult) -> None:
    st.success(f"Predicted class: **{result.predicted_label} ({result.predicted_class})**")
    if result.model_estimated_probabilities is not None:
        probability_columns = st.columns(2)
        probability_columns[0].metric(
            "Model-estimated probability: Non-potable",
            f"{result.model_estimated_probabilities['Non-potable (0)']:.1%}",
        )
        probability_columns[1].metric(
            "Model-estimated probability: Potable",
            f"{result.model_estimated_probabilities['Potable (1)']:.1%}",
        )
    st.caption(DISCLAIMER)


def _render_batch_prediction() -> None:
    st.subheader("Batch CSV prediction")
    st.caption(
        "Upload a UTF-8 CSV with all nine required feature columns. Additional "
        "columns are retained in the download and excluded from inference."
    )
    with st.form("batch_prediction_form"):
        uploaded_file = st.file_uploader(
            "Water-quality samples (CSV)", type=["csv"], key="batch_csv"
        )
        submitted = st.form_submit_button("Predict batch", type="primary")
    if not submitted:
        return
    if uploaded_file is None:
        st.error("Choose a CSV file before starting batch prediction.")
        return

    try:
        model = get_model()
        results = predict_batch_csv(model, uploaded_file.getvalue())
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Could not process this CSV: {exc}")
        return

    st.success(f"Generated predictions for {len(results):,} samples.")
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.download_button(
        "Download predictions as CSV",
        data=prediction_csv_bytes(results),
        file_name=f"{Path(uploaded_file.name).stem}_predictions.csv",
        mime="text/csv",
        type="primary",
    )

    potable_count = int((results["predicted_class"] == 1).sum())
    non_potable_count = int((results["predicted_class"] == 0).sum())
    append_prediction_history(
        st.session_state,
        {
            "timestamp": _record_timestamp(),
            "source": f"Batch CSV: {Path(uploaded_file.name).name}",
            "sample_count": len(results),
            "summary": (
                f"{potable_count} predicted potable; "
                f"{non_potable_count} predicted non-potable"
            ),
            "preview": results.head(5).to_dict(orient="records"),
        },
    )
    st.caption(DISCLAIMER)


def _render_dataset_exploration() -> None:
    st.subheader("Explore the source dataset")
    st.caption(
        "Plots use the existing exploratory-visualization helpers and the "
        "validated project dataset."
    )
    try:
        dataset = get_dataset()
    except (OSError, ValueError) as exc:
        st.error(f"Could not load the project dataset: {exc}")
        return

    distribution_tab, features_tab, correlation_tab, comparison_tab = st.tabs(
        [
            "Potability distribution",
            "Feature distributions",
            "Correlation heatmap",
            "Features by potability",
        ]
    )
    with distribution_tab:
        figure, _ = plot_target_distribution(dataset)
        _show_figure(figure)
    with features_tab:
        figure, _ = plot_feature_distributions(dataset, FEATURE_COLUMNS)
        _show_figure(figure)
    with correlation_tab:
        figure, _ = plot_correlation_heatmap(dataset)
        _show_figure(figure)
    with comparison_tab:
        figure, _ = plot_feature_comparison(
            dataset, feature_columns=FEATURE_COLUMNS
        )
        _show_figure(figure)


def _render_prediction_history() -> None:
    st.subheader("Prediction history")
    st.caption("History is stored in this browser session only.")
    history = get_prediction_history(st.session_state)
    if st.button("Clear session history", disabled=not history):
        clear_prediction_history(st.session_state)
        history = []
        st.success("Session prediction history cleared.")

    if not history:
        st.info("No predictions have been recorded in this session.")
        return

    summary = pd.DataFrame(
        [
            {
                "Time": entry.get("timestamp", ""),
                "Source": entry.get("source", ""),
                "Samples": entry.get("sample_count", 0),
                "Predictions": entry.get("summary", ""),
            }
            for entry in reversed(history)
        ]
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    for index, entry in enumerate(reversed(history)):
        if "input" in entry:
            with st.expander(f"Single sample details — record {index + 1}"):
                st.json(
                    {
                        "features": entry["input"],
                        "model_estimated_probabilities": entry.get(
                            "model_estimated_probabilities"
                        ),
                    }
                )
        if "preview" in entry:
            with st.expander(f"Batch preview — record {index + 1}"):
                st.dataframe(
                    pd.DataFrame(entry["preview"]),
                    use_container_width=True,
                    hide_index=True,
                )


def main() -> None:
    """Render the dashboard and selected application page."""
    st.set_page_config(
        page_title="AquaSense AI",
        page_icon="A",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            background: #f3f8f8;
            border: 1px solid #dce9e9;
            padding: 1rem;
            border-radius: 0.6rem;
        }
        [data-testid="stMetric"] [data-testid="stMetricLabel"],
        [data-testid="stMetric"] [data-testid="stMetricLabel"] *,
        [data-testid="stMetric"] [data-testid="stMetricValue"],
        [data-testid="stMetric"] [data-testid="stMetricValue"] *,
        [data-testid="stMetric"] [data-testid="stMetricDelta"],
        [data-testid="stMetric"] [data-testid="stMetricDelta"] * {
            color: #173b3b !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar:
        st.header("AquaSense AI")
        page = st.radio("Navigate", NAVIGATION, key="navigation")
        st.divider()
        st.caption("Selected model")
        st.write(MODEL_NAME)

    _render_header()
    if page == "Overview":
        _render_overview()
    elif page == "Single prediction":
        _render_single_prediction()
    elif page == "Batch CSV prediction":
        _render_batch_prediction()
    elif page == "Explore dataset":
        _render_dataset_exploration()
    else:
        _render_prediction_history()


main()
