"""Persistence and inference helpers for the selected AquaSense model."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data_loader import DEFAULT_DATA_PATH, FEATURE_COLUMNS
from src.model_training import train_random_forest
from src.preprocessing import load_and_validate_dataset, split_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "aquasense_random_forest.joblib"
MODEL_NAME = "Random Forest"
MODEL_KEY = "random_forest"
TARGET_MAPPING = {0: "Non-potable", 1: "Potable"}
CLASS_PROBABILITY_COLUMNS = {
    0: "model_estimated_probability_non_potable",
    1: "model_estimated_probability_potable",
}


@dataclass(frozen=True)
class PredictionResult:
    """A predicted class and optional model-estimated class probabilities."""

    predicted_class: int
    predicted_label: str
    model_estimated_probabilities: dict[str, float] | None


def metadata_path_for(model_path: str | Path) -> Path:
    """Return the JSON sidecar path associated with a saved model artifact."""
    return Path(model_path).with_suffix(".metadata.json")


def _validate_fitted_model(model: object) -> Pipeline:
    if not isinstance(model, Pipeline):
        raise ValueError("The saved model must be a scikit-learn Pipeline")
    if list(model.named_steps) != ["preprocessing", "classifier"]:
        raise ValueError(
            "The model pipeline must contain preprocessing and classifier steps"
        )
    try:
        check_is_fitted(model)
    except NotFittedError as exc:
        raise ValueError("The model pipeline must be fitted before use") from exc

    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("The selected model must be a Random Forest classifier")
    if classifier.n_estimators != 100 or classifier.random_state != 42:
        raise ValueError("The Random Forest configuration does not match Phase 4")

    feature_names = tuple(getattr(model, "feature_names_in_", ()))
    if feature_names != FEATURE_COLUMNS:
        raise ValueError(
            "The fitted model feature names do not match the expected training schema"
        )
    if set(getattr(classifier, "classes_", ())) != {0, 1}:
        raise ValueError("The fitted model must support both target classes 0 and 1")

    try:
        preprocessor = model.named_steps["preprocessing"].named_steps["preprocessor"]
        transformed_features = tuple(preprocessor.get_feature_names_out())
        numeric_steps = tuple(
            name
            for name, _ in preprocessor.transformers_[0][1].steps
        )
    except (AttributeError, IndexError, KeyError) as exc:
        raise ValueError("The fitted model has an incompatible preprocessing pipeline") from exc
    if transformed_features != FEATURE_COLUMNS:
        raise ValueError(
            "The preprocessing feature names do not match the training schema"
        )
    if numeric_steps != ("imputer",):
        raise ValueError(
            "The Random Forest pipeline must use median imputation without scaling"
        )
    imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    if imputer.strategy != "median":
        raise ValueError("The Random Forest pipeline must use median imputation")
    return model


def _build_metadata(model: Pipeline, training_rows: int) -> dict[str, object]:
    classifier = model.named_steps["classifier"]
    return {
        "model_name": MODEL_NAME,
        "model_key": MODEL_KEY,
        "feature_names": list(FEATURE_COLUMNS),
        "target_mapping": {str(key): value for key, value in TARGET_MAPPING.items()},
        "training_rows": training_rows,
        "training_configuration": {
            "split": {
                "test_size": 0.20,
                "random_state": 42,
                "stratified": True,
            },
            "preprocessing": {
                "imputation": "median",
                "scaling": False,
            },
            "classifier": {
                "n_estimators": classifier.n_estimators,
                "random_state": classifier.random_state,
            },
        },
    }


def train_and_save_selected_model(
    data_path: str | Path | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Fit the Phase 5-selected Random Forest on the fixed training split and save it.

    The held-out test partition is created to preserve the established split but
    is never supplied to a fitting call. The complete imputation/model pipeline
    and a JSON metadata sidecar are saved together.
    """
    dataset = load_and_validate_dataset(data_path or DEFAULT_DATA_PATH)
    split = split_dataset(dataset, test_size=0.20, random_state=42)
    fitted_model = train_random_forest(split.X_train, split.y_train)
    _validate_fitted_model(fitted_model)

    artifact_path = Path(model_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = metadata_path_for(artifact_path)
    joblib.dump(fitted_model, artifact_path)
    with sidecar_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(_build_metadata(fitted_model, len(split.X_train)), metadata_file, indent=2)
        metadata_file.write("\n")
    return fitted_model


def _validate_metadata(metadata: object) -> dict[str, object]:
    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object")
    expected_mapping = {str(key): value for key, value in TARGET_MAPPING.items()}
    if metadata.get("model_name") != MODEL_NAME or metadata.get("model_key") != MODEL_KEY:
        raise ValueError("Model metadata does not identify the selected Random Forest")
    if metadata.get("feature_names") != list(FEATURE_COLUMNS):
        raise ValueError("Model metadata feature names do not match the training schema")
    if metadata.get("target_mapping") != expected_mapping:
        raise ValueError("Model metadata target mapping is incompatible")
    if metadata.get("training_configuration") != {
        "split": {"test_size": 0.20, "random_state": 42, "stratified": True},
        "preprocessing": {"imputation": "median", "scaling": False},
        "classifier": {"n_estimators": 100, "random_state": 42},
    }:
        raise ValueError("Model metadata contains an incompatible training configuration")
    if not isinstance(metadata.get("training_rows"), int) or metadata["training_rows"] < 1:
        raise ValueError("Model metadata must include a positive training row count")
    return metadata


def load_saved_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load and validate a project-generated model and its metadata sidecar.

    Joblib uses Python pickle serialization. Only load artifacts from a trusted
    source; validating a loaded object cannot make an untrusted pickle safe.
    """
    artifact_path = Path(model_path)
    sidecar_path = metadata_path_for(artifact_path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved model artifact not found: {artifact_path}")
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Model metadata sidecar not found: {sidecar_path}")
    try:
        with sidecar_path.open("r", encoding="utf-8") as metadata_file:
            metadata = _validate_metadata(json.load(metadata_file))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model metadata is not valid JSON: {sidecar_path}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read model metadata '{sidecar_path}': {exc}") from exc

    model = _validate_fitted_model(joblib.load(artifact_path))
    classifier = model.named_steps["classifier"]
    expected_classifier = metadata["training_configuration"]["classifier"]
    if classifier.n_estimators != expected_classifier["n_estimators"]:
        raise ValueError("Saved model estimator count does not match its metadata")
    if classifier.random_state != expected_classifier["random_state"]:
        raise ValueError("Saved model random state does not match its metadata")
    return model


def _validate_feature_frame(features: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Input features must be a pandas DataFrame")
    if features.empty:
        raise ValueError("Input features must contain at least one sample")
    if not features.columns.is_unique:
        raise ValueError("Input feature names must be unique")

    missing = [name for name in FEATURE_COLUMNS if name not in features.columns]
    extra = [name for name in features.columns if name not in FEATURE_COLUMNS]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        raise ValueError(f"Input feature columns are incompatible ({'; '.join(details)})")
    if tuple(features.columns) != FEATURE_COLUMNS:
        raise ValueError(
            "Input features must follow the training column order: "
            + ", ".join(FEATURE_COLUMNS)
        )

    validated = features.copy()
    for column in FEATURE_COLUMNS:
        if pd.api.types.is_bool_dtype(validated[column]) or pd.api.types.is_complex_dtype(
            validated[column]
        ):
            raise ValueError(f"Feature '{column}' must contain real numeric values")
        try:
            numeric_values = pd.to_numeric(validated[column], errors="raise")
            values = numeric_values.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Feature '{column}' must contain numeric values or missing values"
            ) from exc
        if np.isinf(values).any():
            raise ValueError(f"Feature '{column}' cannot contain infinite values")
        validated[column] = values
    return validated


def _probabilities_for_sample(
    model: Pipeline, sample: pd.DataFrame
) -> dict[str, float] | None:
    classifier = model.named_steps["classifier"]
    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        return None

    probabilities = np.asarray(predict_proba(sample), dtype=float)
    classes = list(classifier.classes_)
    if probabilities.shape != (1, len(classes)):
        raise ValueError("Model returned probabilities with an incompatible shape")
    by_class = {
        int(class_label): float(probability)
        for class_label, probability in zip(classes, probabilities[0])
    }
    if set(by_class) != {0, 1}:
        raise ValueError("Model probabilities do not include both target classes")
    return {
        "Non-potable (0)": by_class[0],
        "Potable (1)": by_class[1],
    }


def predict_single_sample(
    model: Pipeline, sample: Mapping[str, object] | pd.Series
) -> PredictionResult:
    """Predict one ordered feature mapping or Series, imputing supported missing values."""
    _validate_fitted_model(model)
    if isinstance(sample, pd.Series):
        sample_frame = sample.to_frame().T
    elif isinstance(sample, Mapping):
        sample_frame = pd.DataFrame([sample])
    else:
        raise ValueError("A single sample must be a feature mapping or pandas Series")
    validated = _validate_feature_frame(sample_frame)
    predicted_class = int(model.predict(validated)[0])
    if predicted_class not in TARGET_MAPPING:
        raise ValueError(f"Model returned unsupported class label: {predicted_class}")
    return PredictionResult(
        predicted_class=predicted_class,
        predicted_label=TARGET_MAPPING[predicted_class],
        model_estimated_probabilities=_probabilities_for_sample(model, validated),
    )


def predict_samples(model: Pipeline, samples: pd.DataFrame) -> pd.DataFrame:
    """Predict a batch of ordered samples and return labels and estimated probabilities."""
    _validate_fitted_model(model)
    validated = _validate_feature_frame(samples)
    predictions = np.asarray(model.predict(validated))
    if not np.isin(predictions, tuple(TARGET_MAPPING)).all():
        raise ValueError("Model returned an unsupported target class")

    output = pd.DataFrame(index=samples.index)
    output["predicted_class"] = predictions.astype(int)
    output["predicted_label"] = [
        TARGET_MAPPING[int(prediction)] for prediction in predictions
    ]
    probabilities = getattr(model, "predict_proba", None)
    if callable(probabilities):
        probability_values = np.asarray(probabilities(validated), dtype=float)
        classes = list(model.named_steps["classifier"].classes_)
        if probability_values.shape != (len(validated), len(classes)):
            raise ValueError("Model returned probabilities with an incompatible shape")
        class_positions = {int(class_label): position for position, class_label in enumerate(classes)}
        if set(class_positions) != {0, 1}:
            raise ValueError("Model probabilities do not include both target classes")
        output[CLASS_PROBABILITY_COLUMNS[0]] = probability_values[
            :, class_positions[0]
        ]
        output[CLASS_PROBABILITY_COLUMNS[1]] = probability_values[
            :, class_positions[1]
        ]
    else:
        output[CLASS_PROBABILITY_COLUMNS[0]] = np.nan
        output[CLASS_PROBABILITY_COLUMNS[1]] = np.nan
    return output
