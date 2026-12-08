"""Reusable CSV prediction and in-session history helpers."""

from __future__ import annotations

import csv
from io import BytesIO, StringIO
from typing import MutableMapping

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_loader import FEATURE_COLUMNS
from src.prediction import CLASS_PROBABILITY_COLUMNS, predict_samples

HISTORY_KEY = "aquasense_prediction_history"
HISTORY_LIMIT = 100
PREDICTION_OUTPUT_COLUMNS = (
    "predicted_class",
    "predicted_label",
    *CLASS_PROBABILITY_COLUMNS.values(),
)


def parse_batch_csv(contents: bytes) -> pd.DataFrame:
    """Parse a UTF-8 CSV and require all features without discarding other columns."""
    if not isinstance(contents, bytes) or not contents.strip():
        raise ValueError("Upload a non-empty UTF-8 CSV file")
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV files must use UTF-8 encoding") from exc

    try:
        headers = next(csv.reader(StringIO(text), strict=True))
    except StopIteration as exc:
        raise ValueError("CSV file is empty") from exc
    except csv.Error as exc:
        raise ValueError(f"CSV header is malformed: {exc}") from exc
    if len(headers) != len(set(headers)):
        raise ValueError("CSV column names must be unique")

    try:
        data = pd.read_csv(StringIO(text))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc
    if data.empty:
        raise ValueError("CSV must contain at least one sample")
    if not data.columns.is_unique:
        raise ValueError("CSV column names must be unique")

    missing = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "CSV is missing required feature columns: " + ", ".join(missing)
        )
    collisions = [
        column for column in PREDICTION_OUTPUT_COLUMNS if column in data.columns
    ]
    if collisions:
        raise ValueError(
            "CSV contains reserved prediction output columns: "
            + ", ".join(collisions)
        )
    return data


def predict_batch_csv(model: Pipeline, contents: bytes) -> pd.DataFrame:
    """Predict CSV samples; preserve original columns and append prediction outputs."""
    original = parse_batch_csv(contents)
    ordered_features = original.loc[:, list(FEATURE_COLUMNS)]
    predictions = predict_samples(model, ordered_features)
    return pd.concat(
        [original.reset_index(drop=True), predictions.reset_index(drop=True)],
        axis=1,
    )


def prediction_csv_bytes(results: pd.DataFrame) -> bytes:
    """Serialize prediction results as a downloadable UTF-8 CSV without an index."""
    if not isinstance(results, pd.DataFrame) or results.empty:
        raise ValueError("Prediction results must be a non-empty pandas DataFrame")
    return results.to_csv(index=False).encode("utf-8")


def append_prediction_history(
    session_state: MutableMapping[str, object],
    entry: dict[str, object],
    limit: int = HISTORY_LIMIT,
) -> None:
    """Append one prediction record to bounded session-only history."""
    if limit < 1:
        raise ValueError("History limit must be at least one")
    current = session_state.get(HISTORY_KEY, [])
    if not isinstance(current, list):
        raise ValueError("Prediction history state must be a list")
    session_state[HISTORY_KEY] = [*current, dict(entry)][-limit:]


def get_prediction_history(
    session_state: MutableMapping[str, object],
) -> list[dict[str, object]]:
    """Return a copy of the current session's prediction records."""
    current = session_state.get(HISTORY_KEY, [])
    if not isinstance(current, list):
        raise ValueError("Prediction history state must be a list")
    return [dict(entry) for entry in current if isinstance(entry, dict)]


def clear_prediction_history(session_state: MutableMapping[str, object]) -> None:
    """Clear prediction records from the current session state."""
    session_state[HISTORY_KEY] = []
