# Model Verification Report — Combined Diabetes V1

- **Status:** ALL TESTS PASSED
- **Model & Preprocessor:** Loaded cleanly (`['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']`)
- **Reload Consistency:** 100% identical across synthetic + `2154` test rows
- **Invalid Inputs:** Missing feature, wrong feature count, and non-numeric string all rejected cleanly
- **SHAP & LIME JSON:** Verified valid
