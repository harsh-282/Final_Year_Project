# Heart Disease — Zero-Value Analysis Report (Step 2)

**Dataset:** `heart_disease_cleveland.csv` (`303` rows × `14` columns)  
**Script:** `machine_learning/heart_disease/zero_analysis.py`  
**JSON Report:** `evaluation/heart_zero_analysis_report.json`

| Column | Zero Count | Zero % | NaN Count | Min | Max | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| `sex` | 97 | 32.01% | 0 | 0.0 | 1.0 | Valid category |
| `fbs` | 258 | 85.15% | 0 | 0.0 | 1.0 | Valid category |
| `restecg` | 151 | 49.83% | 0 | 0.0 | 2.0 | Valid category |
| `exang` | 204 | 67.33% | 0 | 0.0 | 1.0 | Valid category |
| `oldpeak` | 99 | 32.67% | 0 | 0.0 | 6.2 | Valid numerical value |
| `ca` | 176 | 58.09% | 4 | 0.0 | 3.0 | Valid vessel count |
| `thal` | 0 | 0.00% | 2 | 3.0 | 7.0 | No zeros observed |
| `target` | 164 | 54.13% | 0 | 0.0 | 1.0 | Valid target class |

- **Suspicious zero columns:** None (`[]`)
- **Out-of-range columns:** None (`[]`)
- **Decision:** All observed zero values are valid categories or measurements; **no zero values were replaced with `NaN`**. Original CSV unchanged.
