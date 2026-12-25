# Diabetes Combined Dataset Experiment — Version 2 (45,768 Records)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/diabetes/experiments/combined_v2_45000/`  
**Dataset:** `machine_learning/diabetes/dataset/diabetes_dataset_45768.csv` (`45,768 × 9`)

This experiment executes the complete 10-step ML + XAI workflow + Leakage Audit on the expanded 45,768-record Diabetes dataset in strict isolation from:
- Original PIMA Diabetes (`768` records, `diabetes_final_model.joblib`)
- Diabetes Combined V1 (`10,768` records, `combined_v1_10768/`)
- Flask backend (`POST /api/diabetes/predict`), React frontend, and MongoDB integration
- Heart Disease and CKD modules
