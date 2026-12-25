# Step 1: Exploratory Data Analysis — Combined Diabetes Dataset (Version 1)

- **Dataset:** `diabetes_dataset_10768.csv` (`10768` rows × `9` columns)
- **Features (`8`):** `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`
- **Target (`Outcome`):** `0` = No Diabetes (`7010`, `65.1%`), `1` = Diabetes (`3758`, `34.9%`)
- **Explicit Missing Values:** `0`
- **Duplicate Rows:** `0` full-row duplicates (`0` feature-only duplicates)
- **Provenance Check:** First 768 rows identical to `pima-indians-diabetes.csv`: `True` (overlap count = `768` rows; `10000` additional rows).

## Descriptive Statistics

| index | count | mean | median | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pregnancies | 10768.0 | 3.3184 | 2.0 | 3.3608 | 0.0 | 1.0 | 2.0 | 4.0 | 17.0 |
| Glucose | 10768.0 | 122.2685 | 121.0 | 32.3448 | 0.0 | 101.0 | 121.0 | 143.0 | 199.0 |
| BloodPressure | 10768.0 | 67.6997 | 70.0 | 18.9518 | 0.0 | 61.0 | 70.0 | 79.0 | 122.0 |
| SkinThickness | 10768.0 | 20.4642 | 23.0 | 15.9184 | 0.0 | 0.0 | 23.0 | 33.0 | 99.0 |
| Insulin | 10768.0 | 81.106 | 34.0 | 115.08 | 0.0 | 0.0 | 34.0 | 130.0 | 846.0 |
| BMI | 10768.0 | 32.6431 | 32.9 | 8.0056 | 0.0 | 28.0 | 32.9 | 37.8 | 67.1 |
| DiabetesPedigreeFunction | 10768.0 | 0.5191 | 0.472 | 0.3128 | 0.078 | 0.291 | 0.472 | 0.689 | 2.42 |
| Age | 10768.0 | 31.8908 | 31.0 | 9.2269 | 21.0 | 24.0 | 31.0 | 38.0 | 81.0 |
| Outcome | 10768.0 | 0.349 | 0.0 | 0.4767 | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 |

## Correlation with `Outcome`

- `Pregnancies`: `0.2232`
- `Glucose`: `0.4708`
- `BloodPressure`: `0.0796`
- `SkinThickness`: `0.0723`
- `Insulin`: `0.1235`
- `BMI`: `0.2481`
- `DiabetesPedigreeFunction`: `0.2243`
- `Age`: `0.3419`
