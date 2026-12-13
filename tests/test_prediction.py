"""Tests for src.predict."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import load_wine_dataset
from src.predict import predict_sample


def test_predict_sample_with_dict_input() -> None:
    bundle = load_wine_dataset()
    sample = bundle.X.iloc[0].to_dict()
    result = predict_sample(sample)

    assert result["predicted_class_index"] == int(bundle.y.iloc[0])
    assert result["predicted_target_name"] in bundle.target_names
    assert 0.0 <= result["confidence"] <= 1.0
    assert pytest.approx(sum(result["probabilities"].values()), abs=1e-4) == 1.0


def test_predict_sample_with_list_input() -> None:
    bundle = load_wine_dataset()
    sample = bundle.X.iloc[65].tolist()
    result = predict_sample(sample)
    assert result["predicted_class_index"] in {0, 1, 2}


def test_predict_sample_rejects_missing_feature() -> None:
    bundle = load_wine_dataset()
    incomplete = bundle.X.iloc[0].to_dict()
    del incomplete["alcohol"]
    with pytest.raises(ValueError, match="Missing required feature"):
        predict_sample(incomplete)


def test_predict_sample_rejects_nan_value() -> None:
    bundle = load_wine_dataset()
    bad_sample = bundle.X.iloc[0].to_dict()
    bad_sample["proline"] = float(np.nan)
    with pytest.raises(ValueError, match="NaN"):
        predict_sample(bad_sample)
