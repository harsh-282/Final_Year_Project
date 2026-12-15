# Week 7 – Testing & Validation Summary Report

- **Generated (UTC):** 2026-12-15T15:03:47.649892+00:00
- **Flask Base URL:** `http://localhost:5000`
- **Flask Reachable:** `True`
- **Overall Validation Status:** **FAIL**

## Totals

- **Total Tests:** 46
- **Passed:** 42
- **Failed:** 4
- **Blocked (API Unavailable):** 0

## Prediction Consistency Results

| Disease | Sample | Direct vs Saved | Max Diff (D vs S) | Saved vs API | Max Diff (S vs A) | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Diabetes | diabetes_synthetic_low_risk | PASS | 0.00e+00 | PASS | 0.00e+00 | PASS |
| Diabetes | diabetes_synthetic_high_risk | PASS | 0.00e+00 | PASS | 0.00e+00 | PASS |
| Diabetes | diabetes_synthetic_zero_unrecorded | PASS | 0.00e+00 | PASS | 0.00e+00 | PASS |
| Heart Disease | heart_synthetic_low_risk | PASS | 0.00e+00 | FAIL | 4.88e-05 | FAIL |
| Heart Disease | heart_synthetic_high_risk | PASS | 0.00e+00 | FAIL | 2.92e-05 | FAIL |
| Chronic Kidney Disease (CKD) | ckd_synthetic_low_risk | PASS | 0.00e+00 | FAIL | 1.87e-05 | FAIL |
| Chronic Kidney Disease (CKD) | ckd_synthetic_high_risk | PASS | 0.00e+00 | FAIL | 1.89e-05 | FAIL |

## Edge-Case Results Summary

| Disease | Endpoint | Total | Passed | Failed | Blocked | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Diabetes | /api/diabetes/predict | 13 | 13 | 0 | 0 | PASS |
| Heart Disease | /api/heart/predict | 13 | 13 | 0 | 0 | PASS |
| Chronic Kidney Disease (CKD) | /api/ckd/predict | 13 | 13 | 0 | 0 | PASS |

## Identified Issues

- Saved vs API mismatch in heart_disease (heart_synthetic_low_risk): Difference <= 5e-5 is consistent with 4-decimal API rounding.
- Saved vs API mismatch in heart_disease (heart_synthetic_high_risk): Difference <= 5e-5 is consistent with 4-decimal API rounding.
- Saved vs API mismatch in ckd (ckd_synthetic_low_risk): Difference <= 5e-5 is consistent with 4-decimal API rounding.
- Saved vs API mismatch in ckd (ckd_synthetic_high_risk): Difference <= 5e-5 is consistent with 4-decimal API rounding.
