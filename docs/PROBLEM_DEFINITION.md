# Problem Definition

## Task Formulation

- **Problem Type:** Multi-class Supervised Classification
- **Input Space:** $\mathbf{x} \in \mathbb{R}^{13}$ (13 continuous physicochemical properties of a wine sample)
- **Output Space:** $y \in \{0, 1, 2\}$ corresponding to `class_0`, `class_1`, and `class_2` (three Italian wine cultivars)

## Why This Problem Matters

Automated chemical authentication helps verify wine cultivar origin from laboratory spectroscopy and titration measurements without subjective human tasting. From an ML engineering standpoint, the dataset presents a classic challenge: features span vastly different numerical scales (from `0.13` to `1,680`) and exhibit moderate class imbalance (`59 / 71 / 48`).

## Success Criteria

1. **Zero Data Leakage:** All scaling parameters ($\mu, \sigma$) are computed exclusively on training folds.
2. **Macro-Averaged Performance:** Because `class_2` has fewer samples (48) than `class_1` (71), we optimize and report **Macro-F1** alongside Accuracy so minority-class performance is weighted equally.
3. **Reproducibility:** Fixed `RANDOM_STATE = 42` across splitting, cross-validation, and model initialization.
