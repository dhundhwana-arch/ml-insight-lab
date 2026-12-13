# Project Overview — ML INSIGHT LAB

**Author:** Divyesh Bambhaniya (`dhundhwana-arch`)  
**Primary Framework:** Python + Scikit-learn

## Purpose

**ML INSIGHT LAB** is a structured, production-style Machine Learning classification project built to demonstrate sound engineering practices on tabular data. Rather than placing all code in a single ad-hoc script, the repository separates concerns across data ingestion (`src/data_loader.py`), preprocessing (`src/preprocessing.py`), training and cross-validation (`src/train.py`), evaluation and plotting (`src/evaluate.py`), inference (`src/predict.py`), and automated testing (`tests/`).

## End-to-End Workflow

1. **Ingestion & Validation:** `load_wine_dataset()` loads the 178-sample UCI Wine dataset and enforces schema, numeric dtype, non-NaN, and label checks.
2. **Stratified Splitting:** `split_dataset()` partitions the data into 142 training samples (80%) and 36 test samples (20%) with `stratify=True` and `random_state=42`.
3. **Leak-Free Pipelines:** Every candidate classifier is wrapped in a Scikit-learn `Pipeline` whose first step is a `ColumnTransformer` applying `StandardScaler` to all 13 features—fitted strictly on training folds.
4. **Model Comparison & Selection:** Logistic Regression, Random Forest, and Calibrated RBF-SVM are evaluated via 5-fold `StratifiedKFold` cross-validation. `svm_rbf` is selected via CV Macro-F1 (`0.9865`).
5. **Evaluation & Inference:** `evaluate.py` produces metrics, confusion matrices, and plots; `predict.py` loads `models/best_model.joblib` for reproducible predictions.
