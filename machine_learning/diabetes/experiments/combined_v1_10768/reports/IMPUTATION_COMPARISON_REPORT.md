# Imputation Comparison — Combined Diabetes Dataset (Version 1)

| Imputation | Model | CV_Acc | CV_F1 | CV_ROC_AUC | Test_Acc | Test_F1 | Test_ROC_AUC | Test_Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Median | Logistic Regression | 0.7913 | 0.6755 | 0.8535 | 0.7878 | 0.6724 | 0.8535 | 0.1434 |
| Median | Random Forest | 0.7959 | 0.6857 | 0.8565 | 0.7999 | 0.6958 | 0.8581 | 0.1416 |
| KNN (k=5) | Logistic Regression | 0.7908 | 0.6764 | 0.8529 | 0.7883 | 0.6729 | 0.8536 | 0.1435 |
| KNN (k=5) | Random Forest | 0.7945 | 0.6834 | 0.8555 | 0.7981 | 0.6873 | 0.8552 | 0.1423 |
