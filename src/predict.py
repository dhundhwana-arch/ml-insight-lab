"""Inference module and CLI for predicting wine cultivar classes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import CULTIVAR_DISPLAY_NAMES, load_wine_dataset
from src.utils import MODELS_DIR, get_logger, load_json

logger = get_logger(__name__)


def load_trained_model(
    model_path: Path = MODELS_DIR / "best_model.joblib",
    metadata_path: Path = MODELS_DIR / "model_metadata.json",
) -> tuple[Any, dict[str, Any]]:
    """Load serialized Scikit-learn pipeline and metadata."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python -m src.train` first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. Run `python -m src.train` first."
        )
    model = joblib.load(model_path)
    metadata = load_json(metadata_path)
    return model, metadata


def _prepare_input_dataframe(
    features: dict[str, float] | list[float] | np.ndarray | pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Validate and convert input features into a properly ordered DataFrame."""
    if isinstance(features, pd.DataFrame):
        missing = [col for col in feature_names if col not in features.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        df = features[feature_names].copy()
    elif isinstance(features, dict):
        missing = [col for col in feature_names if col not in features]
        if missing:
            raise ValueError(f"Missing required feature keys: {missing}")
        df = pd.DataFrame([{col: float(features[col]) for col in feature_names}])
    else:
        arr = np.asarray(features, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(feature_names):
            raise ValueError(
                f"Expected {len(feature_names)} features, received {arr.shape[1]}."
            )
        df = pd.DataFrame(arr, columns=feature_names)

    if df.isna().any().any():
        raise ValueError("Input features contain NaN values.")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Input features contain infinite values.")
    return df


def predict_sample(
    features: dict[str, float] | list[float] | np.ndarray | pd.DataFrame,
    model_path: Path = MODELS_DIR / "best_model.joblib",
    metadata_path: Path = MODELS_DIR / "model_metadata.json",
) -> dict[str, Any]:
    """Predict wine class and probabilities for a single sample."""
    model, metadata = load_trained_model(model_path, metadata_path)
    feature_names: list[str] = metadata["feature_names"]
    target_names: list[str] = metadata["target_names"]

    input_df = _prepare_input_dataframe(features, feature_names)
    pred_idx = int(model.predict(input_df)[0])
    probs = model.predict_proba(input_df)[0]

    probabilities = {
        target_names[i]: round(float(probs[i]), 6) for i in range(len(target_names))
    }

    return {
        "model_used": metadata["best_model_name"],
        "predicted_class_index": pred_idx,
        "predicted_target_name": target_names[pred_idx],
        "predicted_cultivar": CULTIVAR_DISPLAY_NAMES.get(
            pred_idx, target_names[pred_idx]
        ),
        "confidence": round(float(np.max(probs)), 6),
        "probabilities": probabilities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict UCI Wine cultivar class using the trained ML INSIGHT LAB model."
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="JSON string mapping all 13 wine feature names to numeric values.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a demonstration prediction on the first sample of the dataset.",
    )
    args = parser.parse_args()

    if args.sample:
        sample_dict = json.loads(args.sample)
        result = predict_sample(sample_dict)
    else:
        bundle = load_wine_dataset()
        sample_row = bundle.X.iloc[0].to_dict()
        true_label = int(bundle.y.iloc[0])
        result = predict_sample(sample_row)
        result["true_class_index"] = true_label
        result["true_target_name"] = bundle.target_names[true_label]

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
