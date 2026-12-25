# Step 2: Zero-Value Analysis — Combined Diabetes Dataset (Version 1)

- **Dataset:** `diabetes_dataset_10768.csv` (`10768` rows)
- **Rule:** Preserve valid zeros in `Pregnancies` and `Outcome`; treat physiological zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as unrecorded (`NaN`).

| column | zero_count | zero_percentage | interpretation | recommended_action |
| --- | --- | --- | --- | --- |
| Pregnancies | 1477 | 13.72 | Valid zero value | Preserve 0 |
| Glucose | 87 | 0.81 | Unrecorded/biologically invalid zero -> convert to NaN | Convert 0 to NaN and impute (train-only) |
| BloodPressure | 471 | 4.37 | Unrecorded/biologically invalid zero -> convert to NaN | Convert 0 to NaN and impute (train-only) |
| SkinThickness | 3190 | 29.62 | Unrecorded/biologically invalid zero -> convert to NaN | Convert 0 to NaN and impute (train-only) |
| Insulin | 5195 | 48.24 | Unrecorded/biologically invalid zero -> convert to NaN | Convert 0 to NaN and impute (train-only) |
| BMI | 159 | 1.48 | Unrecorded/biologically invalid zero -> convert to NaN | Convert 0 to NaN and impute (train-only) |
| DiabetesPedigreeFunction | 0 | 0.0 | No zeros expected/observed | Preserve |
| Age | 0 | 0.0 | No zeros expected/observed | Preserve |
| Outcome | 7010 | 65.1 | Valid zero value | Preserve 0 |
