# Model Comparison Report — ML INSIGHT LAB

Three diverse classifier families were evaluated inside identical leak-free `ColumnTransformer(StandardScaler)` + Classifier `Pipeline` objects using 5-fold Stratified Cross-Validation on the 142-sample training split (`random_state=42`).

## 1. Cross-Validation vs. Held-Out Test Comparison

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrated RBF-SVM (`svm_rbf`)** | **0.9862 ± 0.0169** | **0.9865 ± 0.0167** | 0.9722 | 0.9778 | 0.9667 | 0.9710 |
| **Logistic Regression** | 0.9791 ± 0.0277 | 0.9796 ± 0.0273 | 0.9722 | 0.9778 | 0.9667 | 0.9710 |
| **Random Forest** | 0.9791 ± 0.0277 | 0.9789 ± 0.0285 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## 2. Why `svm_rbf` Was Selected Over `random_forest`

Although `random_forest` achieved `1.0000` on the specific 36-sample test split, **model selection must never be driven by test-set performance**—doing so leaks test information into the selection decision and risks overfitting to a small 36-sample subset.

Using **5-fold Stratified Cross-Validation** on the 142 training samples:
- `svm_rbf` achieved the highest mean CV Accuracy (**0.9862**) and highest mean CV Macro-F1 (**0.9865**).
- `svm_rbf` also exhibited the **lowest cross-validation standard deviation** (`± 0.0167` Macro-F1 vs. `± 0.0273` for Logistic Regression and `± 0.0285` for Random Forest), indicating more consistent generalization across folds.

Therefore, `svm_rbf` was selected and serialized to `models/best_model.joblib`.
