# Changelog

All notable changes to **ML INSIGHT LAB** will be documented in this file.

## [1.0.0] - 2026-12-13

### Added
- Complete modular ML pipeline (`src/data_loader.py`, `src/preprocessing.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`, `src/utils.py`).
- Leak-free `ColumnTransformer` + `StandardScaler` preprocessing inside Scikit-learn `Pipeline`.
- Multi-model training and 5-fold stratified cross-validation comparing Logistic Regression, Random Forest, and Calibrated RBF-SVM.
- Automated evaluation suite generating confusion matrix, model comparison, EDA, and permutation feature importance charts.
- Four executed Jupyter notebooks (`notebooks/01_data_exploration.ipynb` through `04_model_evaluation.ipynb`).
- Ten comprehensive technical documentation guides in `docs/`.
- Automated `pytest` test suite (14 tests covering data loading, preprocessing, training, and inference).
