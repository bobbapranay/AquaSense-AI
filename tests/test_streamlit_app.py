from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.helpers import (
    HISTORY_KEY,
    append_prediction_history,
    clear_prediction_history,
    get_prediction_history,
    parse_batch_csv,
    predict_batch_csv,
    prediction_csv_bytes,
)
from src.data_loader import FEATURE_COLUMNS
from src.prediction import load_saved_model


@pytest.fixture(scope="module")
def saved_model():
    return load_saved_model()


def _csv_bytes() -> bytes:
    columns = list(reversed(FEATURE_COLUMNS))
    data = pd.DataFrame(
        [[float(index + 1) for index in range(len(columns))]],
        columns=columns,
    )
    data.insert(0, "sample_id", ["sample-1"])
    return data.to_csv(index=False).encode("utf-8")


def test_streamlit_application_starts_without_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert any(element.value == "AquaSense AI" for element in app.title)


def test_single_prediction_form_uses_saved_model_and_records_history():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio(key="navigation").set_value("Single prediction").run(timeout=30)

    assert len(app.number_input) == len(FEATURE_COLUMNS)
    assert {widget.label for widget in app.number_input} == set(FEATURE_COLUMNS)
    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert any("Predicted class:" in element.value for element in app.success)
    assert {
        metric.label for metric in app.metric
    } == {
        "Model-estimated probability: Non-potable",
        "Model-estimated probability: Potable",
    }
    history = app.session_state[HISTORY_KEY]
    assert len(history) == 1
    assert history[0]["source"] == "Single sample"

    app.radio(key="navigation").set_value("Prediction history").run(timeout=30)
    assert not app.exception
    assert app.dataframe
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert app.session_state[HISTORY_KEY] == []


def test_exploration_page_renders_existing_visualizations():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.radio(key="navigation").set_value("Explore dataset").run(timeout=60)

    assert not app.exception
    assert not app.error


def test_batch_csv_validation_preserves_extra_and_original_columns():
    data = parse_batch_csv(_csv_bytes())

    assert data.columns[0] == "sample_id"
    assert set(FEATURE_COLUMNS).issubset(data.columns)
    assert data.loc[0, "sample_id"] == "sample-1"


def test_batch_predictions_and_download_have_expected_columns(saved_model):
    results = predict_batch_csv(saved_model, _csv_bytes())
    downloaded = pd.read_csv(BytesIO(prediction_csv_bytes(results)))

    assert downloaded.columns[:10].tolist() == ["sample_id", *reversed(FEATURE_COLUMNS)]
    assert downloaded.columns[-4:].tolist() == [
        "predicted_class",
        "predicted_label",
        "model_estimated_probability_non_potable",
        "model_estimated_probability_potable",
    ]
    assert len(downloaded) == 1
    assert downloaded.loc[0, "predicted_class"] in (0, 1)
    assert downloaded.loc[0, "predicted_label"] in ("Non-potable", "Potable")
    assert downloaded.loc[0, "model_estimated_probability_potable"] == pytest.approx(
        1 - downloaded.loc[0, "model_estimated_probability_non_potable"]
    )


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"sample_id,ph\n1,7.0\n", "missing required feature columns"),
        (
            b"ph,ph,Hardness,Solids,Chloramines,Sulfate,Conductivity,Organic_carbon,Trihalomethanes,Turbidity\n",
            "column names must be unique",
        ),
        (
            b"ph,Hardness,Solids,Chloramines,Sulfate,Conductivity,Organic_carbon,Trihalomethanes,Turbidity\nbad,1,1,1,1,1,1,1,1\n",
            "must contain numeric values",
        ),
        (b"", "non-empty UTF-8 CSV"),
    ],
)
def test_batch_csv_reports_invalid_headers_and_values(saved_model, contents, message):
    with pytest.raises(ValueError, match=message):
        predict_batch_csv(saved_model, contents)


def test_session_history_appends_limits_and_clears_records():
    state = {}
    first = {"source": "Single sample", "summary": "Potable"}
    append_prediction_history(state, first, limit=2)
    append_prediction_history(state, {"source": "Batch CSV", "summary": "1 sample"}, limit=2)
    append_prediction_history(state, {"source": "Single sample", "summary": "Non-potable"}, limit=2)

    history = get_prediction_history(state)
    assert len(history) == 2
    assert history[0]["summary"] == "1 sample"
    assert state[HISTORY_KEY] == history

    clear_prediction_history(state)
    assert get_prediction_history(state) == []
