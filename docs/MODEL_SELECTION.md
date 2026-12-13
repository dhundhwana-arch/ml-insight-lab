# Model Selection

## Candidate Algorithms

We intentionally compare three distinct algorithm families in `src/train.py`:

1. **Logistic Regression (`max_iter=1000`):** A linear, interpretable probabilistic classifier that models log-odds per class. Serves as our strong linear baseline.
2. **Random Forest (`n_estimators=200`):** An ensemble of 200 decision trees trained on bootstrap samples. Captures non-linear feature interactions and is naturally scale-invariant.
3. **Calibrated RBF-SVM (`CalibratedClassifierCV(SVC(kernel="rbf"))`):** A Support Vector Machine with a Radial Basis Function kernel that learns smooth non-linear margin boundaries in standardized 13D space, wrapped in `CalibratedClassifierCV(cv=3)` for well-calibrated probabilities.

## Observed Results & Final Selection

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Test Accuracy |
| :--- | :---: | :---: | :---: |
| **Calibrated RBF-SVM (`svm_rbf`)** | **0.9862 ± 0.0169** | **0.9865 ± 0.0167** | 0.9722 |
| **Logistic Regression** | 0.9791 ± 0.0277 | 0.9796 ± 0.0273 | 0.9722 |
| **Random Forest** | 0.9791 ± 0.0277 | 0.9789 ± 0.0285 | 1.0000 |

**Decision:** `svm_rbf` is selected because it achieved the highest 5-fold CV Macro-F1 (`0.9865`) and the lowest cross-validation variance (`± 0.0167`). Selecting on CV rather than the 36-sample test set prevents test-set overfitting.
