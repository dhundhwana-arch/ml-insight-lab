"""Tests for src.train."""

from __future__ import annotations

import joblib

from src.train import train_and_select_models


def test_train_and_select_models_creates_artifacts(tmp_path) -> None:
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"

    metadata = train_and_select_models(
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        test_size=0.20,
        random_state=42,
        cv_folds=5,
    )

    assert (models_dir / "best_model.joblib").exists()
    assert (models_dir / "logistic_regression.joblib").exists()
    assert (models_dir / "random_forest.joblib").exists()
    assert (models_dir / "svm_rbf.joblib").exists()
    assert (models_dir / "model_metadata.json").exists()
    assert (outputs_dir / "training_summary.json").exists()

    assert metadata["best_model_name"] in {
        "logistic_regression",
        "random_forest",
        "svm_rbf",
    }
    for model_metrics in metadata["models"].values():
        assert model_metrics["cv_accuracy_mean"] >= 0.90
        assert model_metrics["test_accuracy"] >= 0.90

    loaded_model = joblib.load(models_dir / "best_model.joblib")
    assert hasattr(loaded_model, "predict")
    assert hasattr(loaded_model, "predict_proba")
