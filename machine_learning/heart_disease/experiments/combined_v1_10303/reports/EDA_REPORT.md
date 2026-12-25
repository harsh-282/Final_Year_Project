# EDA Report — Heart Disease Combined V1 (10,303 Records)

- **Dataset:** `machine_learning/heart_disease/dataset/heart_disease_dataset_10303.csv`
- **Shape:** `10303` rows × `14` columns (`13` input features + `target`)
- **Target Distribution:** `0` (No Heart Disease) = `5577` (54.13%), `1` (Heart Disease) = `4726` (45.87%)
- **Duplicate Rows:** `0`
- **Missing Values:** `ca` = `128` (1.2424%), `thal` = `58` (0.5629%)
- **Provenance Check:** `297` of 297 non-null original Cleveland records appear verbatim in this dataset (nested/overlapping expansion).

## Descriptive Statistics (Numerical Features)

| Feature | Mean | Median | Std | Min | Max | IQR Outliers |
|---|---:|---:|---:|---:|---:|---:|
| age | 54.3658 | 55.0 | 9.1025 | 29.0 | 77.0 | 0 |
| trestbps | 131.5296 | 131.0 | 17.3537 | 94.0 | 200.0 | 62 |
| chol | 246.5733 | 242.0 | 50.396 | 126.0 | 564.0 | 177 |
| thalach | 149.6307 | 151.0 | 23.2404 | 71.0 | 202.0 | 41 |
| oldpeak | 1.066 | 0.7 | 1.1635 | 0.0 | 6.2 | 512 |
