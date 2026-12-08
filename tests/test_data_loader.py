import pandas as pd
import pytest

from src.data_loader import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    get_dataset_info,
    load_dataset,
    validate_required_columns,
    validate_target_column,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    values = {column: [1.0, 2.0] for column in FEATURE_COLUMNS}
    values[TARGET_COLUMN] = [0, 1]
    return pd.DataFrame(values)


def test_load_dataset_reads_valid_csv(tmp_path, sample_data):
    csv_path = tmp_path / "water.csv"
    sample_data.to_csv(csv_path, index=False)

    loaded = load_dataset(csv_path)

    assert loaded.shape == sample_data.shape
    assert loaded.columns.tolist() == sample_data.columns.tolist()


def test_load_dataset_reads_project_dataset():
    loaded = load_dataset()

    assert not loaded.empty
    assert set(FEATURE_COLUMNS + (TARGET_COLUMN,)).issubset(loaded.columns)


def test_load_dataset_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Water quality dataset not found"):
        load_dataset(tmp_path / "missing.csv")


def test_load_dataset_reports_empty_file(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read water quality dataset"):
        load_dataset(csv_path)


def test_required_column_validation_reports_missing_feature(sample_data):
    columns = sample_data.drop(columns=["Sulfate"]).columns

    with pytest.raises(ValueError, match="Sulfate"):
        validate_required_columns(columns)


def test_target_column_validation_rejects_missing_target(sample_data):
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        validate_target_column(sample_data.drop(columns=[TARGET_COLUMN]))


@pytest.mark.parametrize("invalid_labels", [[0, 2], [0, None]])
def test_target_column_validation_rejects_invalid_labels(sample_data, invalid_labels):
    sample_data[TARGET_COLUMN] = invalid_labels

    with pytest.raises(ValueError, match="only non-missing values 0 or 1"):
        validate_target_column(sample_data)


def test_dataset_info_reports_structure_and_quality(sample_data):
    sample_data.loc[0, "ph"] = None
    sample_data = pd.concat([sample_data, sample_data.iloc[[1]]], ignore_index=True)

    info = get_dataset_info(sample_data)

    assert info["shape"] == (3, len(FEATURE_COLUMNS) + 1)
    assert info["columns"] == sample_data.columns.tolist()
    assert info["missing_values"]["ph"] == 1
    assert info["duplicate_rows"] == 1
