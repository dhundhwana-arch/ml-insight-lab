"""Tests for src.data_loader."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    EXPECTED_NUM_FEATURES,
    load_wine_dataset,
    save_processed_splits,
    validate_dataset,
)


def test_load_wine_dataset_shape_and_types() -> None:
    bundle = load_wine_dataset()
    assert bundle.X.shape == (178, EXPECTED_NUM_FEATURES)
    assert len(bundle.y) == 178
    assert len(bundle.feature_names) == EXPECTED_NUM_FEATURES
    assert bundle.target_names == ["class_0", "class_1", "class_2"]
    assert not bundle.X.isna().any().any()


def test_validate_dataset_rejects_nan() -> None:
    bundle = load_wine_dataset()
    bad_x = bundle.X.copy()
    bad_x.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_dataset(bad_x, bundle.y)


def test_validate_dataset_rejects_wrong_feature_count() -> None:
    bundle = load_wine_dataset()
    bad_x = bundle.X.iloc[:, :5]
    with pytest.raises(ValueError, match="Expected 13 features"):
        validate_dataset(bad_x, bundle.y)


def test_validate_dataset_rejects_length_mismatch() -> None:
    bundle = load_wine_dataset()
    with pytest.raises(ValueError, match="Length mismatch"):
        validate_dataset(bundle.X.iloc[:10], bundle.y)


def test_save_processed_splits(tmp_path) -> None:
    bundle = load_wine_dataset()
    train_path, test_path = save_processed_splits(
        bundle.X.iloc[:142],
        bundle.X.iloc[142:],
        bundle.y.iloc[:142],
        bundle.y.iloc[142:],
        output_dir=tmp_path,
    )
    assert train_path.exists()
    assert test_path.exists()
    train_df = pd.read_csv(train_path)
    assert "target" in train_df.columns
    assert len(train_df) == 142
