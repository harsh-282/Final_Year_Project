# Zero-Value Analysis Report — Diabetes Combined V2 (45,768 Records)

| Feature | Zero Count | Zero % | Valid Zero? | Treatment |
|---|---:|---:|:---:|---|
| Pregnancies | 6601 | 14.42% | Yes | Preserve as valid count |
| Glucose | 323 | 0.71% | No | Treat 0 as NaN -> impute median |
| BloodPressure | 2112 | 4.61% | No | Treat 0 as NaN -> impute median |
| SkinThickness | 13524 | 29.55% | No | Treat 0 as NaN -> impute median |
| Insulin | 22263 | 48.64% | No | Treat 0 as NaN -> impute median |
| BMI | 647 | 1.41% | No | Treat 0 as NaN -> impute median |
| DiabetesPedigreeFunction | 0 | 0.0% | No | Keep (no zeros observed) |
| Age | 0 | 0.0% | No | Keep (no zeros observed) |
| Outcome | 29796 | 65.1% | Yes | Preserve as target class |
