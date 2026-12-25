# CKD Combined Dataset Experiment — Version 2 (45,400 Records)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/ckd/experiments/combined_v2_45000/`  
**Dataset:** `machine_learning/ckd/dataset/kidney_disease_dataset_45400.csv` (`45,400 × 25`)

This experiment executes the complete 10-step ML + XAI workflow + Leakage Audit on the expanded 45,400-record CKD dataset in strict isolation from:
- Original UCI CKD (`400` records, `ckd_model.joblib`)
- CKD Combined V1 (`10,400` records, `combined_v1_10400/`)
- Flask backend (`POST /api/ckd/predict`), React frontend, and MongoDB integration
- Diabetes and Heart Disease modules
