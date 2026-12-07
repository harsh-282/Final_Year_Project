# Development Plan & Team Collaboration Guide

## 1. Phased Project Roadmap

### Phase 1: Master Setup & Architecture Skeleton (Current Phase)
- Establish the modular `frontend/`, `backend/`, `machine_learning/`, and `docs/` directory layout.
- Set up React + Vite SPA with independent placeholder pages and shared `ResultCard`.
- Set up Flask REST API with independent route/controller files and placeholder `null` responses.
- Configure PyMongo connection module (`MONGO_URI` via environment variables) with graceful fallback.
- Verify frontend build and backend endpoint checks.

### Phase 2: Dataset Verification & Preprocessing (Per Disease)
- Select and verify peer-reviewed public datasets for Heart Disease, Diabetes, and CKD.
- Document exact feature names, units, missing-value strategies, and target encodings.
- Update each disease's frontend form schema and backend input validator to match the verified dataset columns.
- Build reproducible preprocessing pipelines (`preprocessing/`) saved with Joblib.

### Phase 3: Ensemble ML Training & Explainability (XAI)
- Train baseline models (e.g., Logistic Regression, Random Forest, Gradient Boosting / XGBoost) and ensemble combinations (e.g., Voting / Stacking) on laptop CPU.
- Evaluate models using stratified cross-validation, accuracy, precision, recall, F1-score, and ROC-AUC.
- Generate global and local explanations using SHAP and LIME.
- Serialize validated preprocessing + ensemble artifacts to `saved_models/` and deploy into `backend/models/<disease>/`.

### Phase 4: Full-Stack Integration & Persistence
- Replace placeholder `null` responses in `heart_controller.py`, `diabetes_controller.py`, and `ckd_controller.py` with live Joblib model inference and SHAP/LIME top feature contributions.
- Persist prediction events and user/session records to MongoDB Atlas via `database/mongodb.py`.
- Enhance `ResultCard.jsx` to render probability indicators and feature contribution breakdowns.

### Phase 5: Testing & Final Academic Submission
- Write unit and API integration tests for each disease endpoint.
- Conduct end-to-end testing across all three modules.
- Finalize project report, architecture diagrams, and viva presentation.

---

## 2. Four-Member Git Branching Workflow

To allow four team members to work in parallel without merge conflicts, isolate work by module and branch:

| Team Member | Primary Ownership | Dedicated Branch | Owned Paths |
|---|---|---|---|
| Member 1 | Heart Disease Module | `feature/heart-disease-module` | `machine_learning/heart_disease/`, `backend/controllers/heart_controller.py`, `backend/routes/heart_routes.py`, `frontend/src/pages/HeartDisease.jsx` |
| Member 2 | Diabetes Module | `feature/diabetes-module` | `machine_learning/diabetes/`, `backend/controllers/diabetes_controller.py`, `backend/routes/diabetes_routes.py`, `frontend/src/pages/Diabetes.jsx` |
| Member 3 | CKD Module | `feature/ckd-module` | `machine_learning/ckd/`, `backend/controllers/ckd_controller.py`, `backend/routes/ckd_routes.py`, `frontend/src/pages/CKD.jsx` |
| Member 4 | Core Platform, UI, DB & Integration | `feature/core-platform` | `frontend/src/components/`, `frontend/src/services/`, `backend/app.py`, `backend/database/`, `docs/` |

### Branching Rules
1. Keep `main` always stable and demo-ready.
2. Create an integration branch `develop` from `main`.
3. Each member branches off `develop`:
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/<module-name>
   ```
4. Never modify another disease module's files directly on your feature branch.
5. Do not commit `.env`, datasets (`*.csv`, `*.xlsx`), or large model binaries (`*.joblib`, `*.pkl`).
6. Open a Pull Request into `develop`, verify `/api/health`, frontend build (`npm run build`), and the module's `/predict` endpoint before merging.
