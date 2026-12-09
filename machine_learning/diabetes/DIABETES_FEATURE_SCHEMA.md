# Diabetes Dataset Feature Schema

**Project Title:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** Diabetes Prediction (`machine_learning/diabetes/`)  
**Purpose:** Document the finalized Diabetes dataset feature schema for consistent ML development, Flask API validation, and React frontend integration.

---

## 1. Dataset Overview

- **Dataset:** PIMA Indians Diabetes Dataset (`dataset/pima-indians-diabetes.csv`)
- **Dataset Dimensions:** `768` rows × `9` columns
- **Number of Input Features:** `8`
- **Target Column:** `Outcome`
- **Target Labels:**
  - `0` = No Diabetes
  - `1` = Diabetes

> **Important:** The model input feature order listed below must remain unchanged to stay compatible with the trained preprocessing pipeline and `saved_models/diabetes_final_model.joblib`.

---

## 2. Finalized Input Feature Schema (Exact Model Order)

| Order | Feature Name | Description | Unit |
|---:|---|---|---|
| 1 | `Pregnancies` | Number of times pregnant | Count |
| 2 | `Glucose` | Plasma glucose concentration | mg/dL |
| 3 | `BloodPressure` | Diastolic blood pressure | mmHg |
| 4 | `SkinThickness` | Triceps skinfold thickness | mm |
| 5 | `Insulin` | 2-hour serum insulin | μU/mL |
| 6 | `BMI` | Body Mass Index | kg/m² |
| 7 | `DiabetesPedigreeFunction` | Diabetes pedigree function score | Unitless |
| 8 | `Age` | Age of the individual | Years |

---

## 3. Target Variable

| Column Name | Values | Meaning |
|---|---|---|
| `Outcome` | `0` | No Diabetes |
| `Outcome` | `1` | Diabetes |

---

## 4. Integration & Documentation Notes

1. **Source Verification:** The units and feature descriptions above follow the conventional PIMA Indians Diabetes dataset documentation and should be cross-checked against the dataset source if the dataset is ever replaced or updated.
2. **Zero-Value Handling:** In the preprocessing pipeline, `0` values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are treated as unrecorded measurements (`NaN`) and imputed using training-set medians, whereas `0` in `Pregnancies` and `Outcome` is treated as a valid value.
3. **Cross-Layer Consistency:** This schema serves as the single source of truth across:
   - **Machine Learning:** `preprocessing/preprocess.py`, `training/`, `evaluation/`, `explainability/`, and `testing/`.
   - **Backend API:** `POST /api/diabetes/predict` (`backend/controllers/diabetes_controller.py`).
   - **Frontend UI:** `frontend/src/pages/Diabetes.jsx`.
