# Machine Learning Fundamentals

## 1. What Is Machine Learning?

Machine Learning (ML) is a subfield of artificial intelligence in which algorithms learn statistical patterns from historical data to make predictions or decisions on new, unseen data—without being explicitly programmed with hard-coded `if/else` rules.

In traditional programming, a developer writes rules (`if alcohol > 13.5 and proline > 1000: return class_0`). In ML, we provide examples of inputs and known outcomes, and the algorithm discovers the optimal decision boundaries automatically.

## 2. Supervised vs. Unsupervised Learning

| Paradigm | Input Data | Goal | Example |
| :--- | :--- | :--- | :--- |
| **Supervised Learning** | Features $X$ + Ground-Truth Labels $y$ | Learn a mapping $f(X) \rightarrow y$ | Predicting wine cultivar (`class_0`, `class_1`, `class_2`) from 13 chemical measurements (used in this project). |
| **Unsupervised Learning** | Features $X$ only (no labels) | Discover hidden structure, clusters, or lower-dimensional projections | Grouping unlabeled wines into 3 clusters using K-Means or visualizing structure with PCA. |

## 3. Features and Labels

- **Features ($X$):** The measurable input attributes describing each observation. In ML INSIGHT LAB, $X$ is a $178 \times 13$ matrix of chemical measurements (`alcohol`, `malic_acid`, `flavanoids`, `proline`, etc.).
- **Labels ($y$):** The target variable we want to predict. Here, $y$ is a 1D vector of 178 integer cultivar codes (`0`, `1`, or `2`).

## 4. Generalization and Overfitting

- **Overfitting** occurs when a model memorizes noise or quirks specific to the training set, achieving near-perfect training accuracy while failing on new samples.
- **Generalization** is the ability of a trained model to perform accurately on unseen data.
- **How ML INSIGHT LAB Prevents Overfitting:** We use a held-out 20% test set, 5-fold Stratified Cross-Validation on the training split, and leak-free `Pipeline` encapsulation.
