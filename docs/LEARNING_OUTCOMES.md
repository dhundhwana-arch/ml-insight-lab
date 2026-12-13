# Learning Outcomes

Completing **ML INSIGHT LAB** demonstrates practical mastery of the following Machine Learning engineering competencies:

1. **Problem Framing:** Translating a domain classification task into a mathematical multi-class formulation with appropriate macro-averaged metrics.
2. **Data Validation:** Writing defensive schema, dtype, NaN/Inf, and label checks (`src/data_loader.py`) before training.
3. **Leak-Free Preprocessing:** Encapsulating `StandardScaler` inside `ColumnTransformer` and `Pipeline` so test statistics never leak into training.
4. **Stratified Evaluation:** Using `stratify=y` and `StratifiedKFold` to preserve class ratios and measure cross-fold stability.
5. **Principled Model Selection:** Comparing Logistic Regression, Random Forest, and Calibrated RBF-SVM using CV Macro-F1 rather than peeking at the held-out test set.
6. **Reproducibility & Testing:** Persisting serialized pipelines (`joblib`), deterministic seeds (`RANDOM_STATE=42`), executed notebooks, and automated `pytest` verification.
