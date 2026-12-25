# Diabetes Combined Dataset Experiment — Version 1 (`combined_v1_10768`)

Isolated 10-step ML experiment on `machine_learning/diabetes/dataset/diabetes_dataset_10768.csv` (`10,768` rows × `9` columns), kept completely separate from the original `768`-record PIMA experiment.

## Execution Order (from `Clinical-Decision-Support/`)
```powershell
python machine_learning\diabetes\experiments\combined_v1_10768\evaluation\eda.py
python machine_learning\diabetes\experiments\combined_v1_10768\preprocessing\zero_analysis.py
python machine_learning\diabetes\experiments\combined_v1_10768\preprocessing\handle_missing_values.py
python machine_learning\diabetes\experiments\combined_v1_10768\preprocessing\preprocess.py
python machine_learning\diabetes\experiments\combined_v1_10768\preprocessing\imputation_comparison.py
python machine_learning\diabetes\experiments\combined_v1_10768\training\train.py
python machine_learning\diabetes\experiments\combined_v1_10768\training\ensemble.py
python machine_learning\diabetes\experiments\combined_v1_10768\training\stacking_ensemble.py
python machine_learning\diabetes\experiments\combined_v1_10768\training\hyperparameter_tuning.py
python machine_learning\diabetes\experiments\combined_v1_10768\evaluation\evaluate.py
python machine_learning\diabetes\experiments\combined_v1_10768\explainability\explain.py
python machine_learning\diabetes\experiments\combined_v1_10768\training\save_final_model.py
python machine_learning\diabetes\experiments\combined_v1_10768\testing\test_final_model.py
```

## Final Selected Model
- **`Stacking (Tuned)`** (`saved_models/diabetes_final_model.joblib`, `saved_models/diabetes_model_metadata.json`)
- **Training 5-Fold CV:** Acc `0.8029 ± 0.0038`, F1 `0.6931 ± 0.0108`, ROC-AUC `0.8669 ± 0.0072`
- **Held-Out Test (`2,154`):** Acc `0.8018`, Prec `0.7543`, Rec `0.6410`, F1 `0.6930`, ROC-AUC `0.8653`, PR-AUC `0.7957`, Brier `0.1386`
