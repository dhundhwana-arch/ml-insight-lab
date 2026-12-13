# Feature Engineering & Scaling

## 1. Why Feature Scaling Matters

In the UCI Wine dataset, `proline` ranges from `278` to `1680`, whereas `nonflavanoid_phenols` ranges from `0.13` to `0.66`. Distance-based and gradient-based algorithms (such as **Logistic Regression** and **RBF-SVM**) are sensitive to feature magnitude: without scaling, `proline` would dominate Euclidean distances and gradient updates.

We apply **Standardization (`StandardScaler`)**, transforming each feature to zero mean and unit variance:

$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

## 2. What Is Data Leakage & How We Prevent It

**Data leakage** occurs when information from the validation or test set influences the training process—for example, calling `scaler.fit_transform(X)` on the entire dataset before `train_test_split`. That leaks the test set's mean and variance into the training features, inflating evaluation metrics.

In `src/preprocessing.py` and `src/train.py`, we prevent leakage by placing `StandardScaler` inside a `ColumnTransformer` within a Scikit-learn `Pipeline`:
- During `cross_validate()`, Scikit-learn fits `StandardScaler` **only** on the 4 training folds and transforms the 5th validation fold.
- During final fitting, `StandardScaler` is fitted **only** on `X_train` (142 samples) and applied to `X_test` (36 samples).
