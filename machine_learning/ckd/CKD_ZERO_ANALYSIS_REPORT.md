# CKD — Zero-Value Analysis Report (Step 2)

**Dataset:** `kidney_disease.csv` (`400` rows × `26` columns; `id` & `classification` excluded)  
**Script:** `machine_learning/ckd/zero_analysis.py`  
**JSON Report:** `evaluation/ckd_zero_analysis_report.json`

| Column | Zero Count | Zero % | Observed Min | Observed Max | Interpretation |
|---|---:|---:|---:|---:|---|
| `al` (Albumin) | 199 | 49.75% | 0.0 | 5.0 | Valid zero (ordinal absence; preserved) |
| `su` (Sugar) | 290 | 72.50% | 0.0 | 5.0 | Valid zero (ordinal absence; preserved) |
| All other 22 predictors | 0 | 0.00% | — | — | No zeros observed |

- **Suspicious zero columns:** None (`[]`)
- **Outlier notes observed (retained as recorded):** `sod` min = `4.5`, `pot` max = `47.0`, `sc` max = `76.0`.
- **Decision:** Valid zeros (`al=0`, `su=0`) are preserved; original CSV unchanged.
