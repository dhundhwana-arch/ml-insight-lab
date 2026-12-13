"""Model evaluation, visualization generation, and markdown reporting."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_wine_dataset
from src.preprocessing import get_feature_summary, split_dataset
from src.utils import (
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_directories,
    get_logger,
    load_json,
    save_json,
)

logger = get_logger(__name__)


def _plot_eda_class_distribution(
    y: pd.Series, target_names: list[str], output_path: Path
) -> None:
    counts = y.value_counts().sort_index()
    labels = [f"{target_names[idx]} (Class {idx})" for idx in counts.index]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, counts.values, color=["#2E4057", "#048A81", "#8B2635"])
    ax.set_title("UCI Wine Dataset — Target Class Distribution", fontsize=13, pad=12)
    ax.set_ylabel("Number of Samples", fontsize=11)
    ax.set_ylim(0, max(counts.values) + 12)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            str(val),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_correlation_heatmap(X: pd.DataFrame, output_path: Path) -> None:
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=False,
        square=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (UCI Wine Dataset)", fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    cm: np.ndarray, target_names: list[str], model_name: str, output_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(
    models_metrics: dict[str, dict[str, Any]], output_path: Path
) -> None:
    names = list(models_metrics.keys())
    cv_acc = [models_metrics[m]["cv_accuracy_mean"] for m in names]
    test_acc = [models_metrics[m]["test_accuracy"] for m in names]
    test_f1 = [models_metrics[m]["test_f1_macro"] for m in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - width, cv_acc, width, label="5-Fold CV Accuracy", color="#2E4057")
    ax.bar(x, test_acc, width, label="Test Accuracy", color="#048A81")
    ax.bar(x + width, test_f1, width, label="Test Macro-F1", color="#D1495B")

    ax.set_title("Model Performance Comparison", fontsize=13, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ").title() for n in names])
    ax.set_ylim(0.85, 1.03)
    ax.set_ylabel("Score", fontsize=11)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: list[str],
    model_name: str,
    output_path: Path,
) -> None:
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        importances = np.mean(np.abs(classifier.coef_), axis=0)
        xlabel = "Mean |Standardized Coefficient|"
    elif hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        xlabel = "Feature Importance (Gini)"
    else:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=15,
            random_state=RANDOM_STATE,
            scoring="accuracy",
        )
        importances = perm.importances_mean
        xlabel = "Permutation Importance (Mean Accuracy Drop)"

    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(
        np.array(feature_names)[order],
        importances[order],
        color="#048A81",
    )
    ax.set_title(f"Feature Importance — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_models(
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate the saved best model and generate charts and metrics JSON."""
    ensure_directories()
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = models_dir / "model_metadata.json"
    best_model_path = models_dir / "best_model.joblib"
    if not metadata_path.exists() or not best_model_path.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found. Run `python -m src.train` first."
        )

    metadata = load_json(metadata_path)
    best_model_name = metadata["best_model_name"]
    best_pipeline = joblib.load(best_model_path)

    bundle = load_wine_dataset()
    split = split_dataset(
        bundle.X,
        bundle.y,
        test_size=metadata.get("test_size", TEST_SIZE),
        random_state=metadata.get("random_state", RANDOM_STATE),
        stratify=True,
    )

    y_pred = best_pipeline.predict(split.X_test)
    cm = confusion_matrix(split.y_test, y_pred)
    cls_report_dict = classification_report(
        split.y_test,
        y_pred,
        target_names=bundle.target_names,
        output_dict=True,
        zero_division=0,
    )
    cls_report_text = classification_report(
        split.y_test,
        y_pred,
        target_names=bundle.target_names,
        zero_division=0,
    )

    eval_summary = {
        "best_model_name": best_model_name,
        "test_samples": int(len(split.y_test)),
        "accuracy": float(accuracy_score(split.y_test, y_pred)),
        "precision_macro": float(
            precision_score(split.y_test, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(split.y_test, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(split.y_test, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(split.y_test, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(split.y_test, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(split.y_test, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report_dict,
        "feature_summary": get_feature_summary(bundle.X).round(4).to_dict(),
    }

    save_json(eval_summary, outputs_dir / "evaluation_metrics.json")

    _plot_eda_class_distribution(
        bundle.y, bundle.target_names, outputs_dir / "eda_class_distribution.png"
    )
    _plot_correlation_heatmap(bundle.X, outputs_dir / "eda_correlation_heatmap.png")
    _plot_confusion_matrix(
        cm,
        bundle.target_names,
        best_model_name,
        outputs_dir / "confusion_matrix.png",
    )
    _plot_model_comparison(metadata["models"], outputs_dir / "model_comparison.png")
    _plot_feature_importance(
        best_pipeline,
        split.X_test,
        split.y_test,
        bundle.feature_names,
        best_model_name,
        outputs_dir / "feature_importance.png",
    )

    logger.info(
        "Evaluation complete for %s | Test Accuracy: %.4f | Macro-F1: %.4f",
        best_model_name,
        eval_summary["accuracy"],
        eval_summary["f1_macro"],
    )
    logger.info("\n%s", cls_report_text)
    return eval_summary


if __name__ == "__main__":
    evaluate_models()
