# System Architecture

**Project Title:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

## 1. Architectural Overview

The framework follows a modular three-tier architecture designed for independent development of three chronic disease prediction modules (**Heart Disease**, **Diabetes**, and **Chronic Kidney Disease**) and clean integration into one unified web platform.

```text
+-------------------------------------------------------------------+
|                   React + Vite Frontend (SPA)                     |
|  Home | HeartDisease | Diabetes | CKD | About                     |
|  Shared UI: Navbar, Footer, DiseaseCard, ResultCard               |
|  Service Layer: src/services/api.js (Axios)                       |
+---------------------------------+---------------------------------+
                                  | HTTP/JSON (/api/*)
                                  v
+-------------------------------------------------------------------+
|                   Flask REST Backend (Python)                     |
|  CORS + Common Routes (/api/health, /api/history)                 |
|                                                                   |
|  +------------------+  +------------------+  +------------------+ |
|  | heart_routes.py  |  | diabetes_routes  |  | ckd_routes.py    | |
|  | heart_controller |  | diabetes_ctrl    |  | ckd_controller   | |
|  +--------+---------+  +--------+---------+  +--------+---------+ |
|           |                     |                     |           |
|           v                     v                     v           |
|  backend/models/heart  backend/models/diab   backend/models/ckd   |
+---------------------------------+---------------------------------+
                                  | PyMongo (Optional / Lazy)
                                  v
+-------------------------------------------------------------------+
|               MongoDB Atlas (Prediction History & Users)          |
+-------------------------------------------------------------------+
```

## 2. Layer Responsibilities

### Frontend (`frontend/`)
- **Routing (`App.jsx`):** Client-side navigation via `react-router-dom` across `/`, `/heart-disease`, `/diabetes`, `/ckd`, and `/about`.
- **Independent Disease Pages:** Each disease page defines its own configurable feature input schema without sharing clinical input fields across diseases.
- **Shared Output Component (`ResultCard.jsx`):** Consistently renders standardized prediction responses (`success`, `disease`, `prediction`, `probability`, `model_name`, `explanation`).
- **API Client (`services/api.js`):** Centralizes Axios HTTP calls using `VITE_API_BASE_URL` (defaulting to `http://localhost:5000`).

### Backend (`backend/`)
- **App Factory (`app.py`):** Configures Flask, CORS, blueprints, and uniform JSON error handlers (`404`, `405`, `500`).
- **Configuration (`config.py`):** Loads `.env` variables via `python-dotenv` with zero hardcoded credentials.
- **Modular Routes & Controllers:** Each disease has an isolated route blueprint (`routes/<disease>_routes.py`) and controller (`controllers/<disease>_controller.py`).
- **Response Utility (`utils/response.py`):** Enforces the shared prediction JSON schema across all modules.
- **Database Layer (`database/mongodb.py`):** Uses PyMongo to read `MONGO_URI` and gracefully degrades when MongoDB is not configured or unreachable, so frontend and ML modules can still run independently.

### Machine Learning Workspace (`machine_learning/`)
Each disease owns a self-contained ML lifecycle folder:
- `dataset/` — Raw and cleaned datasets (excluded from Git via `.gitignore`).
- `notebooks/` — Exploratory data analysis (EDA) and feature selection experiments.
- `preprocessing/` — Reusable imputation, scaling, and encoding pipelines.
- `training/` — CPU-friendly ensemble model training scripts (Scikit-learn, XGBoost).
- `evaluation/` — Cross-validation, ROC-AUC, confusion matrix, and SHAP/LIME explainability scripts.
- `saved_models/` — Exported `.joblib` artifacts later copied/loaded into `backend/models/<disease>/`.

## 3. Hardware & Security Constraints
- **CPU-First Execution:** Designed for tabular clinical datasets using Scikit-learn, XGBoost, SHAP, and LIME on standard laptops without a dedicated GPU.
- **Credential Safety:** Secrets (`MONGO_URI`) live strictly in `.env` files excluded by `.gitignore`.
- **Non-Diagnostic Scope:** Input schemas remain configurable until verified against target datasets; no unverified clinical ranges or medical validity claims are hardcoded.
