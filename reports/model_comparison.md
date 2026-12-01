# Week 2 model comparison

All five pipelines use the same Week 1 stratified 80:20 split. Five-fold stratified cross-validation is run on training rows only; the held-out test set is evaluated once per model.

| Model | CV accuracy (mean +/- SD) | CV precision (mean +/- SD) | CV recall (mean +/- SD) | CV F1 (mean +/- SD) | Test accuracy | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting **(selected)** | 0.9193 +/- 0.0027 | 0.8886 +/- 0.0070 | 0.8799 +/- 0.0078 | 0.8842 +/- 0.0038 | 0.9183 | 0.8872 | 0.8783 | 0.8827 |
| Logistic Regression | 0.9208 +/- 0.0028 | 0.8935 +/- 0.0037 | 0.8785 +/- 0.0082 | 0.8859 +/- 0.0044 | 0.9187 | 0.8884 | 0.8780 | 0.8832 |
| Linear SVM | 0.9210 +/- 0.0030 | 0.8948 +/- 0.0039 | 0.8774 +/- 0.0084 | 0.8860 +/- 0.0046 | 0.9194 | 0.8909 | 0.8771 | 0.8840 |
| Random Forest | 0.9147 +/- 0.0032 | 0.8902 +/- 0.0038 | 0.8629 +/- 0.0106 | 0.8763 +/- 0.0053 | 0.9155 | 0.8908 | 0.8646 | 0.8775 |
| Decision Tree | 0.8825 +/- 0.0047 | 0.8294 +/- 0.0048 | 0.8363 +/- 0.0133 | 0.8328 +/- 0.0076 | 0.8814 | 0.8245 | 0.8400 | 0.8322 |

## Selected project model

**Gradient Boosting** was selected using the highest mean cross-validation recall, with mean cross-validation F1 as the tie-breaker. Recall is prioritized because a false negative leaves a low-yield field unflagged; F1 helps limit false alarms that consume farm follow-up time.

Selected-model test scores: accuracy 0.9183, precision 0.8872, recall 0.8783, F1 0.8827.

## Cross-validation and test-set differences

No model has a recall or F1 difference of 0.05 or more between its cross-validation mean and held-out test score. Smaller gaps are consistent with ordinary variation between training folds and one independent holdout.

The test scores are a final comparison on the same untouched holdout, not the criterion used to choose the model. The selected artifact is produced by running `python -m src.run_pipeline` and saved at `models/project_model.joblib`.

Metrics describe this supplied dataset and split; they do not establish performance on new farms or seasons.
