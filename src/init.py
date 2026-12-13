"""Package initialization module for ML INSIGHT LAB.

Provides convenient access to package metadata and directory initialization.
"""

from src import __author__, __license__, __version__
from src.utils import ensure_directories

__all__ = ["__version__", "__author__", "__license__", "ensure_directories"]
