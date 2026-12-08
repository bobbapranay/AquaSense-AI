import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import src.prediction as prediction
from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN
from src.preprocessing import split_dataset


@pytest.fixture(scope="module")
def saved_model(tmp_path_factory):
    rng = np.random.default_rng(42)
    row_count = 100
    features = pd.DataFrame(
        rng.normal(size=(row_count, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    target = (features["ph"] + features["Hardness"] > 0).astype(int)
    features.loc[features.index[::13], "ph"] = np.nan
    dataset = features.assign(**{TARGET_COLUMN: target})

    directory = tmp_path_factory.mktemp("prediction_model")
    data_path = directory / "synthetic_water.csv"
    model_path = directory / "aquasense_random_forest.joblib"
    dataset.to_csv(data_path, index=False)
    model = prediction.train_and_save_selected_model(data_path, model_path)
    loaded_model = prediction.load_saved_model(model_path)
    return {
        "dataset": dataset,
        "data_path": data_path,
        "model_path": model_path,
        "model": model,
        "loaded_model": loaded_model,
    }


def _sample(dataset: pd.DataFrame) -> pd.Series:
    return dataset.loc[:, list(FEATURE_COLUMNS)].iloc[0].copy()


def test_training_saves_loadable_random_forest_and_metadata(saved_model):
    artifact = saved_model
    model = artifact["loaded_model"]
    metadata_path = prediction.metadata_path_for(artifact["model_path"])

    assert artifact["model_path"].is_file()
    assert metadata_path.is_file()
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["classifier"], RandomForestClassifier)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_name"] == "Random Forest"
    assert metadata["model_key"] == "random_forest"
    assert metadata["feature_names"] == list(FEATURE_COLUMNS)
    assert metadata["target_mapping"] == {"0": "Non-potable", "1": "Potable"}
    assert metadata["training_rows"] == 80
    assert metadata["training_configuration"]["classifier"] == {
        "n_estimators": 100,
        "random_state": 42,
    }


def test_single_sample_prediction_returns_label_and_estimated_probabilities(saved_model):
    result = prediction.predict_single_sample(
        saved_model["loaded_model"], _sample(saved_model["dataset"])
    )

    assert result.predicted_class in (0, 1)
    assert result.predicted_label == prediction.TARGET_MAPPING[result.predicted_class]
    assert set(result.model_estimated_probabilities) == {
        "Non-potable (0)",
        "Potable (1)",
    }
    assert sum(result.model_estimated_probabilities.values()) == pytest.approx(1.0)


def test_batch_prediction_returns_labels_and_probabilities(saved_model):
    samples = saved_model["dataset"].loc[:, list(FEATURE_COLUMNS)].iloc[:5].copy()

    results = prediction.predict_samples(saved_model["loaded_model"], samples)

    assert len(results) == 5
    assert results["predicted_class"].isin((0, 1)).all()
    assert results["predicted_label"].tolist() == [
        prediction.TARGET_MAPPING[value]
        for value in results["predicted_class"]
    ]
    assert results[
        [
            prediction.CLASS_PROBABILITY_COLUMNS[0],
            prediction.CLASS_PROBABILITY_COLUMNS[1],
        ]
    ].notna().all().all()
    np.testing.assert_allclose(
        results[
            [
                prediction.CLASS_PROBABILITY_COLUMNS[0],
                prediction.CLASS_PROBABILITY_COLUMNS[1],
            ]
        ].sum(axis=1),
        1.0,
    )


def test_single_and_batch_predictions_are_consistent(saved_model):
    sample = _sample(saved_model["dataset"])
    single_result = prediction.predict_single_sample(
        saved_model["loaded_model"], sample
    )
    batch_result = prediction.predict_samples(
        saved_model["loaded_model"], sample.to_frame().T
    ).iloc[0]

    assert single_result.predicted_class == batch_result["predicted_class"]
    assert single_result.predicted_label == batch_result["predicted_label"]
    assert single_result.model_estimated_probabilities["Non-potable (0)"] == pytest.approx(
        batch_result[prediction.CLASS_PROBABILITY_COLUMNS[0]]
    )
    assert single_result.model_estimated_probabilities["Potable (1)"] == pytest.approx(
        batch_result[prediction.CLASS_PROBABILITY_COLUMNS[1]]
    )


def test_pipeline_schema_matches_training_order(saved_model):
    model = saved_model["loaded_model"]

    assert tuple(model.feature_names_in_) == FEATURE_COLUMNS
    assert tuple(
        model.named_steps["preprocessing"]
        .named_steps["preprocessor"]
        .get_feature_names_out()
    ) == FEATURE_COLUMNS


@pytest.mark.parametrize("batch", [False, True])
def test_missing_values_are_imputed_by_the_saved_pipeline(saved_model, batch):
    sample = _sample(saved_model["dataset"])
    sample["ph"] = np.nan
    model = saved_model["loaded_model"]

    if batch:
        result = prediction.predict_samples(model, sample.to_frame().T)
        assert result["predicted_class"].iloc[0] in (0, 1)
    else:
        result = prediction.predict_single_sample(model, sample)
        assert result.predicted_class in (0, 1)


def test_rejects_missing_extra_and_misordered_features(saved_model):
    model = saved_model["loaded_model"]
    sample = _sample(saved_model["dataset"])

    with pytest.raises(ValueError, match="missing: Sulfate"):
        prediction.predict_single_sample(model, sample.drop("Sulfate"))

    extra_feature = sample.to_dict()
    extra_feature["Unexpected"] = 1.0
    with pytest.raises(ValueError, match="unexpected: Unexpected"):
        prediction.predict_single_sample(model, extra_feature)

    misordered = sample.iloc[::-1]
    with pytest.raises(ValueError, match="training column order"):
        prediction.predict_single_sample(model, misordered)


@pytest.mark.parametrize(
    ("feature_value", "message"),
    [
        ("not-a-measurement", "must contain numeric values"),
        (float("inf"), "cannot contain infinite values"),
        (float("-inf"), "cannot contain infinite values"),
    ],
)
def test_rejects_non_numeric_and_infinite_values(saved_model, feature_value, message):
    sample = _sample(saved_model["dataset"]).astype(object)
    sample["ph"] = feature_value

    with pytest.raises(ValueError, match=message):
        prediction.predict_single_sample(saved_model["loaded_model"], sample)


def test_rejects_malformed_and_empty_prediction_inputs(saved_model):
    model = saved_model["loaded_model"]

    with pytest.raises(ValueError, match="feature mapping or pandas Series"):
        prediction.predict_single_sample(model, [1.0] * len(FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="at least one sample"):
        prediction.predict_samples(model, pd.DataFrame(columns=FEATURE_COLUMNS))
    with pytest.raises(ValueError, match="must be a pandas DataFrame"):
        prediction.predict_samples(model, [[1.0] * len(FEATURE_COLUMNS)])


def test_load_rejects_missing_artifact_and_incompatible_metadata(tmp_path, saved_model):
    with pytest.raises(FileNotFoundError, match="Saved model artifact not found"):
        prediction.load_saved_model(tmp_path / "missing.joblib")

    copied_model = tmp_path / "copied.joblib"
    copied_model.write_bytes(saved_model["model_path"].read_bytes())
    prediction.metadata_path_for(copied_model).write_text(
        json.dumps({"model_name": "Decision Tree"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not identify the selected Random Forest"):
        prediction.load_saved_model(copied_model)


def test_training_workflow_fits_only_the_training_partition(
    tmp_path, saved_model, monkeypatch
):
    dataset = pd.read_csv(saved_model["data_path"])
    expected_split = split_dataset(dataset, test_size=0.20, random_state=42)
    original_trainer = prediction.train_random_forest
    fitted_indices = []

    def record_training_rows(X_train, y_train):
        fitted_indices.append(X_train.index.copy())
        assert X_train.index.equals(y_train.index)
        return original_trainer(X_train, y_train)

    monkeypatch.setattr(prediction, "train_random_forest", record_training_rows)
    prediction.train_and_save_selected_model(
        saved_model["data_path"], tmp_path / "train_boundary.joblib"
    )

    assert len(fitted_indices) == 1
    assert fitted_indices[0].equals(expected_split.X_train.index)
    assert fitted_indices[0].intersection(expected_split.X_test.index).empty
