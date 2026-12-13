# ML INSIGHT LAB — Intelligent Machine Learning Classification System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

**Developer:** Divyesh Bambhaniya ([@dhundhwana-arch](https://github.com/dhundhwana-arch))  
**Category:** Machine Learning  
**Framework:** Python + Scikit-learn

ML INSIGHT LAB is an end-to-end, reproducible supervised Machine Learning classification system built on the **UCI Wine Recognition dataset**. It demonstrates data validation, exploratory data analysis, stratified train/test splitting, leak-free preprocessing via Scikit-learn `Pipeline` and `ColumnTransformer`, multi-model comparison with 5-fold stratified cross-validation, model serialization, and CLI/programmatic inference.

---

## 1. Project Objectives

- Demonstrate core Machine Learning fundamentals from problem framing to production-ready inference.
- Enforce strict separation between training and testing data to prevent data leakage.
- Compare linear, tree-based, and kernel-based classifiers using stratified cross-validation and held-out evaluation.
- Provide modular, tested Python source code (`src/`), interactive notebooks (`notebooks/`), and comprehensive technical documentation (`docs/`).

## 2. Problem Statement

Given 13 continuous physicochemical measurements of wine samples (such as alcohol content, malic acid, flavanoids, color intensity, and proline), predict which of three distinct wine cultivars (`class_0`, `class_1`, `class_2`) produced each sample. Accurate multi-class classification requires handling wide feature scale disparities (e.g., `nonflavanoid_phenols` in `[0.13, 0.66]` vs. `proline` in `[278, 1680]`) without leaking test-set statistics into feature scaling.

## 3. Dataset Source & Provenance

- **Dataset:** UCI Wine Recognition Dataset (`sklearn.datasets.load_wine`)
- **Origin:** Chemical analysis of wines grown in the same region in Italy, derived from three different cultivars (originally donated to the UCI Machine Learning Repository by M. Forina et al., Institute of Pharmaceutical and Food Analysis and Technologies, Genoa, Italy).
- **Dimensions:** 178 samples, 13 numeric features, 3 target classes (`class_0`: 59, `class_1`: 71, `class_2`: 48).
- **Missing Values:** None (verified programmatically by `src/data_loader.py`).

## 4. Technology Stack

- **Language:** Python 3.11+
- **ML & Data:** Scikit-learn, NumPy, Pandas, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Notebooks:** Jupyter Notebook (`nbformat`, `nbclient`)
- **Testing:** Pytest

## 5. Machine Learning Architecture

```text
UCI Wine Dataset (178 x 13)
        │
        ▼
Data Validation (src/data_loader.py)
        │
        ▼
Stratified Train/Test Split (80/20 -> 142 Train / 36 Test, seed=42)
        │
        ▼
Scikit-learn Pipeline (Leak-Free)
  ├── ColumnTransformer(StandardScaler)  [fitted ONLY on training folds]
  └── Classifier (Logistic Regression / Random Forest / Calibrated RBF-SVM)
        │
        ▼
5-Fold Stratified Cross-Validation (Selection by CV Macro-F1)
        │
        ▼
Held-Out Test Evaluation + Charts + Model Serialization (models/best_model.joblib)
        │
        ▼
CLI & Python Inference (src/predict.py)
```

## 6. Project Directory Structure

```text
ML-INSIGHT-LAB/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── CONTRIBUTING.md
├── CHANGELOG.md
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── MACHINE_LEARNING_FUNDAMENTALS.md
│   ├── PROBLEM_DEFINITION.md
│   ├── DATASET_DOCUMENTATION.md
│   ├── FEATURE_ENGINEERING.md
│   ├── TRAIN_TEST_SPLITTING.md
│   ├── MODEL_SELECTION.md
│   ├── MODEL_EVALUATION.md
│   ├── LIMITATIONS.md
│   └── LEARNING_OUTCOMES.md
├── data/
│   ├── README.md
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── init.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── models/
│   └── .gitkeep
├── reports/
│   ├── evaluation_report.md
│   └── model_comparison.md
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   └── test_prediction.py
└── outputs/
    └── .gitkeep
```

## 7. Installation Instructions

```bash
git clone https://github.com/dhundhwana-arch/ml-insight-lab.git
cd ml-insight-lab
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Execution Commands

Run the full reproducible pipeline from the repository root:

```bash
# 1. Train candidate models, run 5-fold CV, and serialize the best pipeline
python3 -m src.train

# 2. Evaluate the selected model and generate charts in outputs/
python3 -m src.evaluate

# 3. Run demo inference on a sample
python3 -m src.predict --demo

# 4. Run automated test suite
python3 -m pytest -v
```

Custom JSON prediction example:

```bash
python3 -m src.predict --sample '{"alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6, "magnesium": 127.0, "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29, "color_intensity": 5.64, "hue": 1.04, "od280/od315_of_diluted_wines": 3.92, "proline": 1065.0}'
```

## 9. Model Training Procedure

1. Load and validate the 178-sample dataset (`src/data_loader.py`).
2. Perform a stratified 80/20 split (`random_state=42`): 142 training samples and 36 test samples (`src/preprocessing.py`).
3. Wrap `StandardScaler` inside a `ColumnTransformer` and `Pipeline` for each candidate model (`src/train.py`):
   - **Logistic Regression** (`max_iter=1000`, `random_state=42`)
   - **Random Forest Classifier** (`n_estimators=200`, `random_state=42`)
   - **Calibrated RBF-SVM** (`CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale"), cv=3)`)
4. Evaluate each pipeline with 5-fold `StratifiedKFold` cross-validation on the 142 training samples.
5. Select the winning model using **CV Macro-F1** (avoiding test-set leakage into model selection) and serialize it to `models/best_model.joblib`.

## 10. Evaluation Methodology

Models are evaluated using **Accuracy**, **Macro/Weighted Precision**, **Macro/Weighted Recall**, **Macro/Weighted F1-score**, and the **3x3 Confusion Matrix** on the held-out 36-sample test set (`src/evaluate.py`).

## 11. Actual Evaluation Results & Model Comparison

All numbers below are from executing `python3 -m src.train` and `python3 -m src.evaluate` with `random_state=42`:

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated RBF-SVM (`svm_rbf`)** *(Selected)* | **0.9862 ± 0.0169** | **0.9865 ± 0.0167** | 0.9722 | 0.9778 | 0.9667 | 0.9710 |
| **Logistic Regression** | 0.9791 ± 0.0277 | 0.9796 ± 0.0273 | 0.9722 | 0.9778 | 0.9667 | 0.9710 |
| **Random Forest** | 0.9791 ± 0.0277 | 0.9789 ± 0.0285 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Selected Model:** `svm_rbf` (highest 5-fold CV Macro-F1 at `0.9865` with lowest fold-to-fold variance `± 0.0167`). On the 36-sample test split, `svm_rbf` achieved **35/36 correct (97.22%)**, misclassifying only 1 `class_2` sample as `class_1`. Full breakdowns are in `reports/evaluation_report.md` and `reports/model_comparison.md`.

## 12. Visualizations

Running `python3 -m src.evaluate` generates the following charts in `outputs/`:

- `outputs/eda_class_distribution.png` — Target class counts across the 3 cultivars
- `outputs/eda_correlation_heatmap.png` — 13x13 feature correlation matrix
- `outputs/model_comparison.png` — Side-by-side CV vs. Test comparison
- `outputs/confusion_matrix.png` — Held-out test set confusion matrix
- `outputs/feature_importance.png` — Permutation feature importance for the selected model

## 13. Limitations

- **Small Sample Size:** 178 total samples (36 test samples) means a single sample represents ~2.78% test accuracy.
- **Regional Scope:** All samples come from a single Italian wine-growing region and historical harvest; generalization to other regions or vintages is not guaranteed.
- **No Hyperparameter Grid Search:** Candidate models use sensible defaults rather than exhaustive nested CV tuning.

## 14. Future Improvements

- Add nested cross-validation with `GridSearchCV` / `RandomizedSearchCV`.
- Support batch CSV inference in `src/predict.py`.
- Add GitHub Actions CI workflow for automated `pytest` verification.

## 15. License & Acknowledgements

Released under the [MIT License](LICENSE). Dataset provided by the UCI Machine Learning Repository via Scikit-learn (`load_wine`). Built by **Divyesh Bambhaniya** as a practical Machine Learning engineering project.
