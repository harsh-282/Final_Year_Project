# An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

Final-year B.Tech Artificial Intelligence and Data Science project providing a modular full-stack research platform for three independent chronic disease prediction modules:

1. **Heart Disease Prediction**
2. **Diabetes Prediction**
3. **Chronic Kidney Disease (CKD) Prediction**

> **Academic Notice:** This repository is currently in the **Phase 1 Master Setup** stage. Backend prediction endpoints return standardized `null` placeholder payloads, and frontend input schemas are configurable pending dataset verification. Do not use for medical diagnosis.

---

## Technology Stack

- **Frontend:** React, Vite, JavaScript, CSS, React Router, Axios
- **Backend:** Python, Flask, Flask-CORS
- **Machine Learning (Planned Modules):** Pandas, NumPy, Scikit-learn, XGBoost, SHAP, LIME, Joblib
- **Database:** MongoDB Atlas with PyMongo

---

## Project Structure

```text
Clinical-Decision-Support/
├── frontend/
│   ├── src/
│   │   ├── components/       # Navbar, Footer, DiseaseCard, ResultCard
│   │   ├── pages/            # Home, HeartDisease, Diabetes, CKD, About
│   │   ├── services/         # Axios API client (api.js)
│   │   ├── styles/           # global.css
│   │   ├── App.jsx
│   │   └── main.jsx
│   └── package.json
├── backend/
│   ├── routes/               # heart_routes, diabetes_routes, ckd_routes, common_routes
│   ├── controllers/          # Independent disease controllers
│   ├── database/             # PyMongo connection module (mongodb.py)
│   ├── models/               # Serialized model artifacts per disease
│   ├── utils/                # Standardized JSON response helpers
│   ├── app.py
│   ├── config.py
│   └── requirements.txt
├── machine_learning/
│   ├── heart_disease/        # dataset, notebooks, preprocessing, training, evaluation, saved_models
│   ├── diabetes/             # dataset, notebooks, preprocessing, training, evaluation, saved_models
│   └── ckd/                  # dataset, notebooks, preprocessing, training, evaluation, saved_models
├── docs/
│   ├── system_architecture.md
│   ├── api_contract.md
│   └── development_plan.md
├── .env.example
├── .gitignore
└── README.md
```

---

## Environment Configuration

1. Copy `.env.example` to `.env` in `Clinical-Decision-Support/`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Update `MONGO_URI` in `.env` with your MongoDB Atlas connection string (leave blank if developing without a database; the app starts normally without it).
3. Never commit `.env` or any credentials to Git.

---

## Running the Backend (Flask)

From `Clinical-Decision-Support/backend`:

```powershell
# 1. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install backend dependencies
pip install -r requirements.txt

# 3. Start the Flask development server
python app.py
```

> **Windows Note (ML Dependencies):** When installing `machine_learning/requirements.txt` (including `joblib`, `scikit-learn`, `xgboost`, `shap`, and `lime`), keep your virtual environment in a short path (for example `C:\venvs\cds-ml`) or enable Windows Long Paths (`LongPathsEnabled`) to avoid Windows' 260-character path limit.

The API will run at `http://localhost:5000`. Verify health status at `GET http://localhost:5000/api/health`.

---

## Running the Frontend (React + Vite)

From `Clinical-Decision-Support/frontend`:

```powershell
# 1. Install npm dependencies
npm install

# 2. Start the Vite development server
npm run dev
```

The web dashboard will open at `http://localhost:5173`.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health & MongoDB connection status |
| `POST` | `/api/heart/predict` | Heart Disease placeholder prediction |
| `POST` | `/api/diabetes/predict` | Diabetes placeholder prediction |
| `POST` | `/api/ckd/predict` | CKD placeholder prediction |
| `GET` | `/api/history` | Recent prediction records (if MongoDB is connected) |

See [docs/api_contract.md](docs/api_contract.md) for full request/response schemas and [docs/development_plan.md](docs/development_plan.md) for the 4-member Git branching strategy.
