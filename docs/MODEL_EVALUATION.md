# Model Evaluation

## Classification Metrics Explained

- **Accuracy:** Fraction of all predictions that are correct. Easy to interpret, but can mask poor performance on smaller classes when classes are imbalanced.
- **Precision:** Of all samples predicted as class $c$, how many truly belong to class $c$ ($\frac{TP}{TP + FP}$). High precision minimizes false alarms.
- **Recall:** Of all true samples of class $c$, how many did the model find ($\frac{TP}{TP + FN}$). High recall minimizes missed detections.
- **F1-Score:** Harmonic mean of Precision and Recall ($2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$). **Macro-F1** averages F1 equally across all 3 classes.

## Confusion Matrix

A **Confusion Matrix** is an $N \times N$ grid where rows are true labels and columns are predicted labels. Diagonal cells show correct predictions; off-diagonal cells reveal exact confusion patterns.

For our selected `svm_rbf` model on the 36-sample test set (`0.9722` accuracy, `0.9710` Macro-F1):
- `class_0`: 12/12 correct (Precision 1.00, Recall 1.00)
- `class_1`: 14/14 correct (Precision 0.93, Recall 1.00)
- `class_2`: 9/10 correct, 1 misclassified as `class_1` (Precision 1.00, Recall 0.90)
