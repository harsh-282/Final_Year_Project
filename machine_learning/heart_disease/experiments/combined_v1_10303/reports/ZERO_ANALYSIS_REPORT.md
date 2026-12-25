# Zero-Value Analysis Report — Heart Disease Combined V1 (10,303 Records)

| Feature | Zero Count | Zero % | Valid Zero? | Treatment | Reason |
|---|---:|---:|:---:|---|---|
| age | 0 | 0.0% | No | Keep (no zeros observed) | Continuous age in years; 0 would be invalid for adult cohort. |
| sex | 3283 | 31.8645% | Yes | Preserve as valid category | Valid binary code (0 = Female, 1 = Male). |
| cp | 0 | 0.0% | No | Keep (no zeros observed) | Cleveland chest pain code uses 1..4. |
| trestbps | 0 | 0.0% | No | Keep (no zeros observed) | Resting blood pressure (mmHg); 0 is physiologically impossible. |
| chol | 0 | 0.0% | No | Keep (no zeros observed) | Serum cholesterol (mg/dL); 0 is physiologically impossible. |
| fbs | 8769 | 85.1111% | Yes | Preserve as valid category | Valid binary code (0 = fasting blood sugar <= 120 mg/dL). |
| restecg | 5136 | 49.8496% | Yes | Preserve as valid category | Valid categorical code (0 = Normal resting ECG). |
| thalach | 0 | 0.0% | No | Keep (no zeros observed) | Maximum heart rate achieved; 0 is physiologically impossible. |
| exang | 6927 | 67.2328% | Yes | Preserve as valid category | Valid binary code (0 = No exercise-induced angina). |
| oldpeak | 1637 | 15.8886% | Yes | Preserve as valid measurement | Valid numerical measurement (0.0 = no ST depression induced by exercise). |
| slope | 0 | 0.0% | No | Keep (no zeros observed) | Cleveland ST slope code uses 1..3. |
| ca | 5993 | 58.1675% | Yes | Preserve as valid value | Valid discrete count (0 = 0 major vessels colored by fluoroscopy). |
| thal | 0 | 0.0% | No | Keep (no zeros observed) | Cleveland thalassemia code uses 3, 6, 7. |
| target | 5577 | 54.1299% | Yes | Preserve as target class | Valid target class (0 = No Heart Disease). |
