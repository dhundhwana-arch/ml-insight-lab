# Limitations

1. **Dataset Size (n = 178):** With only 36 test samples, each single prediction shifts test accuracy by `2.78%` (`1/36`). Cross-validation reduces this variance, but larger datasets are needed for production-grade confidence intervals.
2. **Geographic & Vintage Scope:** The UCI Wine dataset reflects wines from a single Italian region. Chemical profiles from other regions, climates, or winemaking techniques fall outside the training distribution.
3. **Static Feature Set:** The model assumes all 13 laboratory measurements are present and finite at inference time; missing-value imputation is not enabled because the source dataset has zero missing values.
4. **Default Hyperparameters:** Candidate models use well-reasoned defaults rather than nested `GridSearchCV` tuning, trading potential marginal gains for simplicity and fast reproducibility.
