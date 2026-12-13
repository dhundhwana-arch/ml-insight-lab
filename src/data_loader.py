"""Dataset loading and validation for the UCI Wine Recognition dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

from src.utils import DATA_PROCESSED_DIR, get_logger

logger = get_logger(__name__)

EXPECTED_NUM_FEATURES = 13
EXPECTED_CLASSES = {0, 1, 2}
CULTIVAR_DISPLAY_NAMES = {
    0: "Cultivar 1 (class_0)",
    1: "Cultivar 2 (class_1)",
    2: "Cultivar 3 (class_2)",
}


@dataclass(frozen=True)
class WineDatasetBundle:
    """Container holding features, target labels, and dataset metadata."""

    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    target_names: list[str]
    description: str


def load_wine_dataset() -> WineDatasetBundle:
    """Load and validate the UCI Wine Recognition dataset from scikit-learn."""
    raw = load_wine(as_frame=True)
    X: pd.DataFrame = raw.data.copy()
    y: pd.Series = raw.target.copy()
    y.name = "target"

    validate_dataset(X, y)

    logger.info(
        "Loaded UCI Wine dataset: %d samples, %d features, %d classes.",
        X.shape[0],
        X.shape[1],
        y.nunique(),
    )

    return WineDatasetBundle(
        X=X,
        y=y,
        feature_names=list(raw.feature_names),
        target_names=list(raw.target_names),
        description=str(raw.DESCR),
    )


def validate_dataset(X: pd.DataFrame, y: pd.Series) -> None:
    """Validate feature matrix and target vector integrity.

    Raises:
        ValueError: If shape, dtypes, missing/infinite values, or labels are invalid.
    """
    if X is None or y is None:
        raise ValueError("Feature matrix X and target vector y must not be None.")

    if X.empty or y.empty:
        raise ValueError("Dataset cannot be empty.")

    if len(X) != len(y):
        raise ValueError(
            f"Length mismatch: X has {len(X)} rows, y has {len(y)} rows."
        )

    if X.shape[1] != EXPECTED_NUM_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_FEATURES} features, got {X.shape[1]}."
        )

    if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
        raise ValueError("All feature columns must be numeric.")

    if X.isna().any().any() or y.isna().any():
        raise ValueError("Dataset contains missing (NaN) values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains infinite (Inf) values.")

    unique_labels = set(int(val) for val in y.unique())
    if not unique_labels.issubset(EXPECTED_CLASSES) or len(unique_labels) < 2:
        raise ValueError(
            f"Unexpected target labels: {sorted(unique_labels)}. "
            f"Expected subset of {sorted(EXPECTED_CLASSES)}."
        )


def save_processed_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[Path, Path]:
    """Persist train and test splits as CSV files in data/processed/."""
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df["target"] = y_train.values
    test_df = X_test.copy()
    test_df["target"] = y_test.values

    train_path = output_dir / "wine_train.csv"
    test_path = output_dir / "wine_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    logger.info("Saved processed splits to %s and %s.", train_path, test_path)
    return train_path, test_path
