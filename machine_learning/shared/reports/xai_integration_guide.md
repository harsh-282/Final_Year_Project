# XAI Integration Guide for Backend & Frontend Developers

**Module:** `machine_learning/shared/xai/`  
**Primary Functions:** `generate_explanation()`, `preload_disease()`, `build_history_record()`

---

## 1. Quick Usage in Flask Controllers

Add `machine_learning/` to `sys.path` once in `backend/app.py` or a controller, warm up at startup, and call `generate_explanation`:

```python
from pathlib import Path
import sys

ML_ROOT = Path(__file__).resolve().parents[2] / "machine_learning"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from shared.xai.explanation_helpers import generate_explanation, preload_disease
from shared.xai.explanation_schema import build_history_record

# Optional: warm up at Flask startup so first request is < 0.25s
preload_disease("diabetes", init_shap=True, init_lime=False)

# Inside a POST /api/<disease>/predict controller:
# method can be "SHAP" (default) or "LIME"
result = generate_explanation("diabetes", payload, method="SHAP", top_k=8)
history_doc = build_history_record(result, top_n=5)
```

---

## 2. Supported `disease` Keys & Expected Input Schemas

- **`"diabetes"` (`8` features):**
  `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **`"heart_disease"` or `"heart"` (`13` features):**
  `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`
- **`"ckd"` (`24` features):**
  `age`, `bp`, `sg`, `al`, `su`, `rbc`, `pc`, `pcc`, `ba`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`

---

## 3. Standardized Output & History Schemas

- `generate_explanation()` returns the unified JSON structure (`disease`, `model_name`, `prediction`, `explanation`, `global_feature_importance`, `disclaimer`) — see `standardized_explanation_examples.json`.
- `build_history_record(result, top_n=5)` formats the MongoDB-ready history object:
  `{ disease, model_name, prediction, probability, explanation_method, top_features, created_at }`.
- **Error Handling:** `ValueError` is raised for missing features, invalid values, unknown diseases, or unsupported methods (`method` not `"SHAP"` or `"LIME"`). Catch `ValueError` in Flask and return `400 Bad Request`.
- **Important:** Never combine SHAP and LIME values into a single score; always display `explanation.method` clearly.
