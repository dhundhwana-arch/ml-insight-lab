# Contributing to ML INSIGHT LAB

Thank you for your interest in contributing to **ML INSIGHT LAB**!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/dhundhwana-arch/ml-insight-lab.git
   cd ml-insight-lab
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Contribution Guidelines

- Follow PEP 8 style conventions and include type hints and docstrings on new functions.
- Never fit preprocessing transformers on the full dataset; always encapsulate preprocessing inside a Scikit-learn `Pipeline`.
- Add or update unit tests in `tests/` for any new feature or bug fix.
- Verify all tests pass before opening a pull request:
  ```bash
  python3 -m pytest -v
  ```
