"""Tests for src.preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import load_wine_dataset
from src.preprocessing import build_preprocessor, get_feature_summary, split_dataset


def test_stratified_split_preserves_proportions() -> None:
    bundle = load_wine_dataset()
    split = split_dataset(bundle.X, bundle.y, test_size=0.20, random_state=42, stratify=True)

    assert len(split.X_train) == 142
    assert len(split.X_test) == 36

    full_props = bundle.y.value_counts(normalize=True).sort_index()
    test_props = split.y_test.value_counts(normalize=True).sort_index()
    assert np.allclose(full_props.values, test_props.values, atol=0.03)


def test_invalid_test_size_raises() -> None:
    bundle = load_wine_dataset()
    with pytest.raises(ValueError, match="test_size"):
        split_dataset(bundle.X, bundle.y, test_size=0.8)


def test_preprocessor_scales_only_when_fitted() -> None:
    bundle = load_wine_dataset()
    split = split_dataset(bundle.X, bundle.y)
    preprocessor = build_preprocessor(bundle.feature_names)

    transformed_train = preprocessor.fit_transform(split.X_train)
    assert transformed_train.shape == split.X_train.shape
    assert np.allclose(np.mean(transformed_train, axis=0), 0.0, atol=1e-7)
    assert np.allclose(np.std(transformed_train, axis=0), 1.0, atol=1e-7)


def test_get_feature_summary_columns() -> None:
    bundle = load_wine_dataset()
    summary = get_feature_summary(bundle.X)
    expected_cols = {"count", "mean", "std", "min", "median", "max", "skewness"}
    assert set(summary.columns) == expected_cols
    assert len(summary) == 13
