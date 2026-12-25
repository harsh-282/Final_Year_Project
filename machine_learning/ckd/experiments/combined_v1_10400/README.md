# CKD Combined Dataset Experiment — Version 1 (10,400 Records)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/ckd/experiments/combined_v1_10400/`  
**Dataset:** `machine_learning/ckd/dataset/kidney_disease_dataset_10400.csv` (`10,400 × 25`)

This experiment executes the complete 10-step ML + XAI workflow on the expanded 10,400-record CKD dataset in strict isolation from:
- The original 400-record UCI CKD experiment (`machine_learning/ckd/saved_models/ckd_model.joblib`)
- The Flask backend (`POST /api/ckd/predict`), React frontend, and MongoDB integration
- Diabetes and Heart Disease modules
