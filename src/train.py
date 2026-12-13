"""Model training, cross-validation, comparison, and serialization pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_wine_dataset, save_processed_splits
from src.preprocessing import build_preprocessor, split_dataset
from src.utils import (
    CV_FOLDS,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    ensure_directories,
    get_logger,
    save_json,
)

logger = get_logger(__name__)


def build_candidate_pipelines(feature_names: list[str]) -> dict[str, Pipeline]:
    """Create leak-free Scikit-learn pipelines for candidate classifiers."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_names)),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(
                            kernel="rbf",
                            C=1.0,
                            gamma="scale",
                            random_state=RANDOM_STATE,
                        ),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def train_and_select_models(
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
) -> dict[str, Any]:
    """Run end-to-end training, cross-validation, selection, and saving."""
    ensure_directories()
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_wine_dataset()
    split = split_dataset(
        bundle.X,
        bundle.y,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )
    save_processed_splits(split.X_train, split.X_test, split.y_train, split.y_test)

    pipelines = build_candidate_pipelines(bundle.feature_names)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, pipeline in pipelines.items():
        cv_scores = cross_validate(
            pipeline,
            split.X_train,
            split.y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
                "precision_macro": "precision_macro",
                "recall_macro": "recall_macro",
            },
            n_jobs=1,
        )

        pipeline.fit(split.X_train, split.y_train)
        fitted_pipelines[model_name] = pipeline

        y_pred = pipeline.predict(split.X_test)
        cm = confusion_matrix(split.y_test, y_pred).tolist()

        model_metrics = {
            "cv_accuracy_mean": float(np.mean(cv_scores["test_accuracy"])),
            "cv_accuracy_std": float(np.std(cv_scores["test_accuracy"])),
            "cv_f1_macro_mean": float(np.mean(cv_scores["test_f1_macro"])),
            "cv_f1_macro_std": float(np.std(cv_scores["test_f1_macro"])),
            "cv_precision_macro_mean": float(np.mean(cv_scores["test_precision_macro"])),
            "cv_recall_macro_mean": float(np.mean(cv_scores["test_recall_macro"])),
            "test_accuracy": float(accuracy_score(split.y_test, y_pred)),
            "test_precision_macro": float(
                precision_score(split.y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_recall_macro": float(
                recall_score(split.y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_f1_macro": float(
                f1_score(split.y_test, y_pred, average="macro", zero_division=0)
            ),
            "test_precision_weighted": float(
                precision_score(split.y_test, y_pred, average="weighted", zero_division=0)
            ),
            "test_recall_weighted": float(
                recall_score(split.y_test, y_pred, average="weighted", zero_division=0)
            ),
            "test_f1_weighted": float(
                f1_score(split.y_test, y_pred, average="weighted", zero_division=0)
            ),
            "confusion_matrix": cm,
        }
        results[model_name] = model_metrics

        model_path = models_dir / f"{model_name}.joblib"
        joblib.dump(pipeline, model_path)
        logger.info(
            "Trained %-20s | CV Acc: %.4f (+/- %.4f) | CV F1: %.4f | Test Acc: %.4f",
            model_name,
            model_metrics["cv_accuracy_mean"],
            model_metrics["cv_accuracy_std"],
            model_metrics["cv_f1_macro_mean"],
            model_metrics["test_accuracy"],
        )

    # Select best model primarily by CV Macro-F1, then Test Macro-F1, then CV Accuracy
    best_model_name = max(
        results.keys(),
        key=lambda name: (
            round(results[name]["cv_f1_macro_mean"], 6),
            round(results[name]["test_f1_macro"], 6),
            round(results[name]["cv_accuracy_mean"], 6),
        ),
    )

    best_pipeline = fitted_pipelines[best_model_name]
    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "best_model_name": best_model_name,
        "best_model_path": str(best_model_path),
        "feature_names": bundle.feature_names,
        "target_names": bundle.target_names,
        "n_samples_total": int(len(bundle.X)),
        "n_samples_train": int(len(split.X_train)),
        "n_samples_test": int(len(split.X_test)),
        "test_size": test_size,
        "cv_folds": cv_folds,
        "random_state": random_state,
        "models": results,
    }

    save_json(metadata, models_dir / "model_metadata.json")
    save_json(metadata, outputs_dir / "training_summary.json")
    logger.info("Selected best model: %s -> saved to %s", best_model_name, best_model_path)
    return metadata


if __name__ == "__main__":
    train_and_select_models()
