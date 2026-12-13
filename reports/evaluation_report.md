# Evaluation Report — ML INSIGHT LAB

**Selected Model:** Calibrated RBF-SVM (`svm_rbf`)  
**Dataset:** UCI Wine Recognition (`178` total samples, `142` training, `36` stratified test)  
**Random Seed:** `42`

## 1. Summary Metrics (Held-Out Test Set, n = 36)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **0.9722** (35 / 36) |
| **Macro Precision** | 0.9778 |
| **Macro Recall** | 0.9667 |
| **Macro F1-Score** | 0.9710 |
| **Weighted Precision** | 0.9741 |
| **Weighted Recall** | 0.9722 |
| **Weighted F1-Score** | 0.9720 |

## 2. Per-Class Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `class_0` (Cultivar 1) | 1.0000 | 1.0000 | 1.0000 | 12 |
| `class_1` (Cultivar 2) | 0.9333 | 1.0000 | 0.9655 | 14 |
| `class_2` (Cultivar 3) | 1.0000 | 0.9000 | 0.9474 | 10 |

## 3. Confusion Matrix (Test Set)

Rows represent true labels; columns represent predicted labels:

| True \ Predicted | `class_0` | `class_1` | `class_2` |
| :--- | :---: | :---: | :---: |
| **`class_0`** | **12** | 0 | 0 |
| **`class_1`** | 0 | **14** | 0 |
| **`class_2`** | 0 | 1 | **9** |

Only 1 sample out of 36 (`class_2`) was misclassified as `class_1`. All `class_0` and `class_1` test samples were classified with 100% recall.

## 4. Generated Visual Artifacts

- `outputs/confusion_matrix.png`
- `outputs/feature_importance.png`
- `outputs/model_comparison.png`
- `outputs/eda_class_distribution.png`
- `outputs/eda_correlation_heatmap.png`
