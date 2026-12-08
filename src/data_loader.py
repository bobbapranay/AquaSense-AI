"""Loading and basic validation for the AquaSense AI water quality dataset."""

from pathlib import Path
from typing import Iterable

import pandas as pd

FEATURE_COLUMNS = (
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
)
TARGET_COLUMN = "Potability"
REQUIRED_COLUMNS = FEATURE_COLUMNS + (TARGET_COLUMN,)
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "water_potability.csv"


def validate_required_columns(columns: Iterable[str]) -> None:
    """Raise a clear error when required water quality columns are absent."""
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")


def validate_target_column(data: pd.DataFrame) -> None:
    """Ensure the potability target exists and contains only binary labels."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset is missing required target column: {TARGET_COLUMN}")

    labels = data[TARGET_COLUMN]
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only non-missing values 0 or 1")


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load a CSV dataset and validate its required schema and target labels."""
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"Water quality dataset not found: {csv_path}")

    try:
        data = pd.read_csv(csv_path)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise ValueError(f"Could not read water quality dataset '{csv_path}': {exc}") from exc

    validate_required_columns(data.columns)
    validate_target_column(data)
    return data


def get_dataset_info(data: pd.DataFrame) -> dict[str, object]:
    """Return basic structural and data-quality information for a dataframe."""
    return {
        "shape": data.shape,
        "columns": data.columns.tolist(),
        "dtypes": data.dtypes.astype(str).to_dict(),
        "missing_values": data.isna().sum().to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
    }
