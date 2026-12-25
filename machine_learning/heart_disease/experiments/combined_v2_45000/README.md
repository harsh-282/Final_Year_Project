# Heart Disease Combined Dataset Experiment — Version 2 (45,303 Records)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/heart_disease/experiments/combined_v2_45000/`  
**Dataset:** `machine_learning/heart_disease/dataset/heart_disease_dataset_45303.csv` (`45,303 × 14`)

This experiment executes the complete 10-step ML + XAI workflow + Leakage Audit on the expanded 45,303-record Heart Disease dataset in strict isolation from:
- Original Cleveland Heart Disease (`303` records, `heart_model.joblib`)
- Heart Disease Combined V1 (`10,303` records, `combined_v1_10303/`)
- Flask backend (`POST /api/heart/predict`), React frontend, and MongoDB integration
- Diabetes and CKD modules
