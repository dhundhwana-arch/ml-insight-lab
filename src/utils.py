"""Shared utilities, paths, logging, and JSON helpers for ML INSIGHT LAB."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


def ensure_directories() -> None:
    """Create required project output directories if they do not exist."""
    for directory in (DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def save_json(data: dict[str, Any], filepath: Path) -> Path:
    """Serialize a dictionary to a formatted JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False)
    return filepath


def load_json(filepath: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with filepath.open("r", encoding="utf-8") as f:
        return json.load(f)
