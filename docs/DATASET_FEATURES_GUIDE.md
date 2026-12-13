# Chronic Disease Datasets — Feature Guide & Prediction Direction

**Project Title:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Scope:** Feature reference for Diabetes, Heart Disease, and Chronic Kidney Disease (CKD) datasets.

> **Verification Note:** For **Diabetes**, feature influence is backed by trained Random Forest + SHAP/LIME outputs. For **Heart Disease** and **CKD**, ML training and SHAP/LIME have not been run yet, so directional notes reflect standard clinical/dataset patterns to be verified after training.

---

## 1. Diabetes Dataset (`pima-indians-diabetes.csv`)

- **Dimensions:** `768` rows × `9` columns (`8` input features + `Outcome`)
- **Target (`Outcome`):** `0` = No Diabetes (`500`, `65.1%`), `1` = Diabetes (`268`, `34.9%`)

| # | Feature Name | What It Measures (Unit) | How It Directs Prediction (Observed Model / SHAP) |
|---:|---|---|---|
| 1 | `Glucose` | Plasma glucose concentration (`mg/dL`) | **#1 strongest driver** (`0.1353` mean \|SHAP\|). Higher values strongly push prediction toward `Diabetes (1)`. |
| 2 | `BMI` | Body Mass Index (`kg/m²`) | **#2 strongest driver** (`0.0753` mean \|SHAP\|). Higher BMI increases predicted diabetes probability. |
| 3 | `Age` | Patient age (`Years`) | **#3 driver** (`0.0551`). Older age generally increases predicted risk; younger age pushes risk down. |
| 4 | `DiabetesPedigreeFunction` | Hereditary/family history risk score (`Unitless`) | **#4 driver** (`0.0412`). Higher hereditary score increases predicted risk. |
| 5 | `Insulin` | 2-hour serum insulin (`μU/mL`) | Abnormal/elevated insulin reflects insulin resistance (`0.0341`; `48.70%` zeros imputed via median). |
| 6 | `Pregnancies` | Number of times pregnant (`Count`) | Higher counts slightly increase predicted risk (`0.0281`). |
| 7 | `SkinThickness` | Triceps skinfold thickness (`mm`) | Proxy for subcutaneous body fat (`0.0206`; `29.56%` zeros imputed via median). |
| 8 | `BloodPressure` | Diastolic blood pressure (`mmHg`) | Lowest average SHAP impact (`0.0141`); supports higher risk when combined with elevated Glucose/BMI. |

---

## 2. Heart Disease Dataset (`heart_disease_cleveland.csv`)

- **Dimensions:** `303` rows × `14` columns (`13` input features + `target`)
- **Target (`target`):** `0` = No Heart Disease (`164`, `54.13%`), `1` = Heart Disease (`139`, `45.87%`)

| # | Feature Name | What It Measures | How It Typically Directs Prediction |
|---:|---|---|---|
| 1 | `age` | Age in years | Higher age generally increases cardiovascular risk. |
| 2 | `sex` | Biological sex (`0` / `1`) | Encoded demographic risk factor (verify `0/1` mapping against dataset documentation). |
| 3 | `cp` | Chest pain type (`1–4` code) | Specific chest pain types strongly separate `target = 1` vs `target = 0`. |
| 4 | `trestbps` | Resting blood pressure (`mmHg`) | Higher resting blood pressure indicates arterial hypertension stress. |
| 5 | `chol` | Serum cholesterol (`mg/dL`) | Elevated cholesterol contributes to arterial plaque risk. |
| 6 | `fbs` | Fasting blood sugar > 120 mg/dL (`0` / `1`) | `1` indicates elevated blood sugar, a cardiovascular comorbidity. |
| 7 | `restecg` | Resting ECG result (`0, 1, 2`) | Abnormal ECG codes indicate electrical/ventricular irregularities. |
| 8 | `thalach` | Maximum heart rate achieved | **Lower** maximum heart rate during exercise often correlates with `target = 1`. |
| 9 | `exang` | Exercise-induced angina (`0` / `1`) | `1` (chest pain triggered by exercise) strongly points toward `target = 1`. |
| 10 | `oldpeak` | ST depression induced by exercise | Higher ST depression values indicate myocardial ischemia and push toward `target = 1`. |
| 11 | `slope` | Slope of peak exercise ST segment (`1, 2, 3`) | Flat/downsloping ST segments typically indicate higher risk than upsloping. |
| 12 | `ca` | Major vessels colored by fluoroscopy (`0–3`) | More colored/blocked vessels (`> 0`) strongly indicate `target = 1`. |
| 13 | `thal` | Thalassemia defect code (`3, 6, 7`) | Fixed/reversible defect codes (`6`, `7`) typically push strongly toward `target = 1`. |

---

## 3. Chronic Kidney Disease Dataset (`kidney_disease.csv`)

- **Dimensions:** `400` rows × `26` columns (`id` + `24` input features + `classification`)
- **Target (`classification`):** `ckd` (`248`, `62.0%`), `notckd` (`150`, `37.5%`), `'ckd\t'` (`2`, `0.5%` — requires whitespace normalization)
- **Excluded Column:** `id` (`0–399` row identifier, not a clinical predictor)

| Clinical Group | Feature Names | What They Measure | How They Typically Direct Prediction |
|---|---|---|---|
| **Renal Filtration & Urine Markers** | `sg`, `al`, `su`, `bu`, `sc` | Urine specific gravity (`sg`), albumin (`al`), sugar (`su`), blood urea (`bu`), serum creatinine (`sc`). | **High `sc` and `bu`**, **high `al`/`su`**, and **low `sg`** strongly indicate impaired kidney filtration (`ckd`). |
| **Urine Microscopy** | `rbc`, `pc`, `pcc`, `ba` | Red blood cells (`rbc`), pus cells (`pc`), pus cell clumps (`pcc`), bacteria (`ba`). | `abnormal` (`rbc`/`pc`) or `present` (`pcc`/`ba`) push prediction toward `ckd`. |
| **Blood & Electrolytes** | `bgr`, `sod`, `pot` | Random blood glucose (`bgr`), sodium (`sod`), potassium (`pot`). | High `bgr` and imbalanced `sod`/`pot` levels are associated with `ckd`. |
| **Hematology (Anemia)** | `hemo`, `pcv`, `wc`, `rc`, `ane` | Hemoglobin (`hemo`), packed cell volume (`pcv`), white blood cell count (`wc`), red blood cell count (`rc`), anemia (`ane`). | **Low `hemo`, `pcv`, and `rc`** (`ane = yes`) strongly point toward `ckd` due to reduced erythropoietin. |
| **Vitals & Comorbidities** | `age`, `bp`, `htn`, `dm`, `cad` | Age, blood pressure (`bp`), hypertension (`htn`), diabetes mellitus (`dm`), coronary artery disease (`cad`). | Higher `bp` and `yes` for `htn`, `dm`, or `cad` increase `ckd` risk. |
| **Clinical Symptoms** | `appet`, `pe` | Appetite (`good`/`poor`) and pedal edema (`yes`/`no`). | `appet = poor` and `pe = yes` (swelling) push strongly toward `ckd`. |
