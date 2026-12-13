# Train/Test Splitting & Cross-Validation

## 1. Why Split Data?

Evaluating a model on the same data it trained on measures **memorization**, not **generalization**. By holding out an unseen test set (`20%`, 36 samples) before any preprocessing or training, we obtain an unbiased estimate of real-world performance.

## 2. Stratified Splitting (`stratify=y`)

In a small dataset (178 samples) with unequal class sizes (`59 / 71 / 48`), a purely random split could accidentally under-represent `class_2` in the test set. Passing `stratify=y` to `train_test_split(..., test_size=0.20, random_state=42)` guarantees that both splits preserve the original class proportions:

| Split | `class_0` | `class_1` | `class_2` | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Train (80%)** | 47 | 57 | 38 | **142** |
| **Test (20%)** | 12 | 14 | 10 | **36** |

## 3. Stratified K-Fold Cross-Validation

Rather than tuning or selecting models on the 36-sample test set, `src/train.py` uses **5-Fold `StratifiedKFold`** (`shuffle=True, random_state=42`) on the 142 training samples. Each fold trains on ~113 samples and validates on ~29 samples, giving both a mean score and a standard deviation to measure stability.
