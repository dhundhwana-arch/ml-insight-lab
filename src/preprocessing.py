"""Preprocessing, stratified splitting, and EDA summary helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import RANDOM_STATE, TEST_SIZE, get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DataSplit:
    """Container for stratified train and test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify: bool = True,
) -> DataSplit:
    """Split features and labels into training and test sets.

    Uses stratified sampling by default to preserve class proportions.
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5, got {test_size}.")

    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )

    logger.info(
        "Split dataset (stratify=%s, test_size=%.2f): train=%d, test=%d.",
        stratify,
        test_size,
        len(X_train),
        len(X_test),
    )

    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    """Build an unfitted Scikit-learn ColumnTransformer with StandardScaler.

    Note:
        Never fit this preprocessor on the full dataset. Pass it inside a
        Scikit-learn Pipeline so it is fitted exclusively on training folds.
    """
    return ColumnTransformer(
        transformers=[
            ("numeric_scaler", StandardScaler(), list(feature_names)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_summary(X: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics and skewness for all numeric features."""
    summary = X.describe().T
    summary["median"] = X.median()
    summary["skewness"] = X.skew()
    return summary[["count", "mean", "std", "min", "median", "max", "skewness"]]
