import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Exact verified Chronic Kidney Disease (CKD) feature specification (24 features)
 * matching `ckd_model_metadata.json` and `ckd_model.joblib`.
 */
const CKD_INPUT_FIELDS = [
  { name: "age", label: "Age", unit: "Years", type: "number", min: 1, max: 120, step: "1", integerOnly: true, placeholder: "e.g. 48", hint: "Patient age in years (1–120)" },
  { name: "bp", label: "Blood Pressure", unit: "mmHg", type: "number", min: 30, max: 250, step: "any", placeholder: "e.g. 80", hint: "Diastolic blood pressure (30–250 mmHg)" },
  {
    name: "sg", label: "Specific Gravity", unit: "Ratio", type: "select",
    options: [
      { value: "", label: "Select specific gravity" },
      { value: "1.005", label: "1.005" },
      { value: "1.01", label: "1.010" },
      { value: "1.015", label: "1.015" },
      { value: "1.02", label: "1.020" },
      { value: "1.025", label: "1.025" },
    ],
    hint: "Urine specific gravity (1.005–1.025)",
  },
  {
    name: "al", label: "Albumin", unit: "0–5", type: "select",
    options: [
      { value: "", label: "Select albumin level" },
      { value: "0", label: "0 (Normal)" },
      { value: "1", label: "1" },
      { value: "2", label: "2" },
      { value: "3", label: "3" },
      { value: "4", label: "4" },
      { value: "5", label: "5" },
    ],
    hint: "Urine albumin ordinal scale (0–5)",
  },
  {
    name: "su", label: "Sugar", unit: "0–5", type: "select",
    options: [
      { value: "", label: "Select sugar level" },
      { value: "0", label: "0 (Normal)" },
      { value: "1", label: "1" },
      { value: "2", label: "2" },
      { value: "3", label: "3" },
      { value: "4", label: "4" },
      { value: "5", label: "5" },
    ],
    hint: "Urine sugar ordinal scale (0–5)",
  },
  {
    name: "rbc", label: "Red Blood Cells", unit: "Category", type: "select",
    options: [
      { value: "", label: "Select RBC status" },
      { value: "normal", label: "Normal" },
      { value: "abnormal", label: "Abnormal" },
    ],
    hint: "Microscopic urine RBC",
  },
  {
    name: "pc", label: "Pus Cell", unit: "Category", type: "select",
    options: [
      { value: "", label: "Select pus cell status" },
      { value: "normal", label: "Normal" },
      { value: "abnormal", label: "Abnormal" },
    ],
    hint: "Microscopic pus cells",
  },
  {
    name: "pcc", label: "Pus Cell Clumps", unit: "Category", type: "select",
    options: [
      { value: "", label: "Select clumps status" },
      { value: "notpresent", label: "Not Present" },
      { value: "present", label: "Present" },
    ],
    hint: "Presence of pus cell clumps",
  },
  {
    name: "ba", label: "Bacteria", unit: "Category", type: "select",
    options: [
      { value: "", label: "Select bacteria status" },
      { value: "notpresent", label: "Not Present" },
      { value: "present", label: "Present" },
    ],
    hint: "Urine bacteria presence",
  },
  { name: "bgr", label: "Blood Glucose Random", unit: "mg/dL", type: "number", min: 20, max: 600, step: "any", placeholder: "e.g. 121", hint: "Random blood glucose (20–600 mg/dL)" },
  { name: "bu", label: "Blood Urea", unit: "mg/dL", type: "number", min: 1, max: 450, step: "any", placeholder: "e.g. 36", hint: "Blood urea nitrogen (1–450 mg/dL)" },
  { name: "sc", label: "Serum Creatinine", unit: "mg/dL", type: "number", min: 0.1, max: 80, step: "0.1", placeholder: "e.g. 1.2", hint: "Serum creatinine (0.1–80 mg/dL)" },
  { name: "sod", label: "Sodium", unit: "mEq/L", type: "number", min: 80, max: 180, step: "any", placeholder: "e.g. 137", hint: "Serum sodium (80–180 mEq/L)" },
  { name: "pot", label: "Potassium", unit: "mEq/L", type: "number", min: 1.5, max: 50, step: "0.1", placeholder: "e.g. 4.2", hint: "Serum potassium (1.5–50 mEq/L)" },
  { name: "hemo", label: "Hemoglobin", unit: "g/dL", type: "number", min: 2, max: 22, step: "0.1", placeholder: "e.g. 15.4", hint: "Hemoglobin level (2–22 g/dL)" },
  { name: "pcv", label: "Packed Cell Volume", unit: "%", type: "number", min: 5, max: 65, step: "any", placeholder: "e.g. 44", hint: "Hematocrit / PCV (5–65%)" },
  { name: "wc", label: "White Blood Cell Count", unit: "cells/µL", type: "number", min: 1000, max: 35000, step: "100", placeholder: "e.g. 7800", hint: "WBC count (1000–35000)" },
  { name: "rc", label: "Red Blood Cell Count", unit: "M/µL", type: "number", min: 1.5, max: 9, step: "0.1", placeholder: "e.g. 5.2", hint: "RBC count in millions/µL (1.5–9.0)" },
  {
    name: "htn", label: "Hypertension", unit: "yes / no", type: "select",
    options: [
      { value: "", label: "Select hypertension" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "History of hypertension",
  },
  {
    name: "dm", label: "Diabetes Mellitus", unit: "yes / no", type: "select",
    options: [
      { value: "", label: "Select diabetes" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "History of diabetes mellitus",
  },
  {
    name: "cad", label: "Coronary Artery Disease", unit: "yes / no", type: "select",
    options: [
      { value: "", label: "Select CAD status" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "History of CAD",
  },
  {
    name: "appet", label: "Appetite", unit: "Category", type: "select",
    options: [
      { value: "", label: "Select appetite" },
      { value: "good", label: "Good" },
      { value: "poor", label: "Poor" },
    ],
    hint: "Patient appetite status",
  },
  {
    name: "pe", label: "Pedal Edema", unit: "yes / no", type: "select",
    options: [
      { value: "", label: "Select pedal edema" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "Swelling in lower extremities",
  },
  {
    name: "ane", label: "Anemia", unit: "yes / no", type: "select",
    options: [
      { value: "", label: "Select anemia" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "Clinical anemia indicator",
  },
];

const INITIAL_FORM_STATE = CKD_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

const SAMPLE_CKD_POSITIVE = {
  age: "62",
  bp: "80",
  sg: "1.01",
  al: "2",
  su: "3",
  rbc: "normal",
  pc: "normal",
  pcc: "notpresent",
  ba: "notpresent",
  bgr: "423",
  bu: "53",
  sc: "1.8",
  sod: "135",
  pot: "4.2",
  hemo: "9.6",
  pcv: "31",
  wc: "7500",
  rc: "3.9",
  htn: "no",
  dm: "yes",
  cad: "no",
  appet: "poor",
  pe: "no",
  ane: "yes",
};

const NUMERIC_FIELD_NAMES = new Set([
  "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
  "sod", "pot", "hemo", "pcv", "wc", "rc",
]);

function validateField(field, rawValue) {
  const trimmed = String(rawValue ?? "").trim();
  if (trimmed === "") {
    return `${field.label} is required.`;
  }

  if (field.type === "select") {
    const allowed = field.options.map((o) => o.value).filter((v) => v !== "");
    if (!allowed.includes(trimmed)) {
      return `Please select a valid option for ${field.label}.`;
    }
    return "";
  }

  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return `${field.label} must be a valid finite number.`;
  }
  if (field.integerOnly && !Number.isInteger(num)) {
    return `${field.label} must be a whole integer.`;
  }
  if (num < field.min) {
    return `${field.label} must be at least ${field.min}.`;
  }
  if (num > field.max) {
    return `${field.label} must not exceed ${field.max} ${field.unit}.`;
  }
  return "";
}

function formatApiError(err) {
  if (err.response?.data?.error) {
    return err.response.data.error;
  }
  if (err.code === "ECONNABORTED") {
    return "Request timed out while waiting for the Flask backend. Please try again.";
  }
  if (err.code === "ERR_NETWORK" || !err.response) {
    return "Unable to reach POST /api/ckd/predict. Ensure the Flask backend is running on http://localhost:5000.";
  }
  return `Unexpected server error (HTTP ${err.response.status}).`;
}

function CKD() {
  const [formData, setFormData] = useState(INITIAL_FORM_STATE);
  const [fieldErrors, setFieldErrors] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((prev) => ({ ...prev, [name]: value }));

    if (fieldErrors[name]) {
      const fieldSpec = CKD_INPUT_FIELDS.find((f) => f.name === name);
      const nextErr = fieldSpec ? validateField(fieldSpec, value) : "";
      setFieldErrors((prev) => ({ ...prev, [name]: nextErr }));
    }
  };

  const handleBlur = (event) => {
    const { name, value } = event.target;
    const fieldSpec = CKD_INPUT_FIELDS.find((f) => f.name === name);
    if (!fieldSpec) return;
    const errMsg = validateField(fieldSpec, value);
    setFieldErrors((prev) => ({ ...prev, [name]: errMsg }));
  };

  const handleReset = () => {
    setFormData(INITIAL_FORM_STATE);
    setFieldErrors({});
    setResult(null);
    setError("");
  };

  const handleLoadSample = () => {
    setFormData(SAMPLE_CKD_POSITIVE);
    setFieldErrors({});
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    const nextErrors = {};
    const payload = {};

    for (const field of CKD_INPUT_FIELDS) {
      const errMsg = validateField(field, formData[field.name]);
      if (errMsg) {
        nextErrors[field.name] = errMsg;
      } else {
        const trimmed = String(formData[field.name]).trim();
        payload[field.name] = NUMERIC_FIELD_NAMES.has(field.name)
          ? Number(trimmed)
          : trimmed.toLowerCase();
      }
    }

    if (Object.keys(nextErrors).length > 0) {
      setFieldErrors(nextErrors);
      setError("Please fix the highlighted validation errors before submitting.");
      return;
    }

    setFieldErrors({});
    setLoading(true);

    try {
      const data = await submitDiseasePrediction("ckd", payload);
      setResult(data);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <h1>Chronic Kidney Disease (CKD) Prediction Module</h1>
        <p>
          Renal &amp; hematology assessment workspace connected to{" "}
          <code>POST /api/ckd/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Research Prototype Notice:</strong> Predictions are generated by
        the trained CKD Soft Voting Ensemble pipeline for academic evaluation
        only and must not be used as confirmed medical diagnoses.
      </div>

      {error && (
        <div className="api-error-banner" role="alert">
          <div className="api-error-content">
            <svg
              className="api-error-icon"
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
            <div>
              <div className="api-error-title">Prediction Request Failed</div>
              <div className="api-error-message">{error}</div>
            </div>
          </div>
          <div className="api-error-actions">
            <button
              type="button"
              className="btn-error-dismiss"
              onClick={() => setError("")}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <div className="module-layout">
        <section className="surface-card">
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: "12px",
              marginBottom: "16px",
              flexWrap: "wrap",
            }}
          >
            <h2 style={{ fontSize: "1.15rem" }}>
              Verified CKD Clinical Predictors (24)
            </h2>
            <button
              type="button"
              className="btn-refresh"
              onClick={handleLoadSample}
              disabled={loading}
            >
              Load Sample Case
            </button>
          </div>

          <form onSubmit={handleSubmit} noValidate>
            <div className="form-grid">
              {CKD_INPUT_FIELDS.map((field) => {
                const fieldError = fieldErrors[field.name];
                const inputId = `ckd-${field.name}`;
                const errorId = `${inputId}-error`;

                return (
                  <div key={field.name} className="form-field">
                    <div className="field-label-row">
                      <label htmlFor={inputId}>{field.label}</label>
                      <span className="field-unit">{field.unit}</span>
                    </div>
                    {field.type === "select" ? (
                      <select
                        id={inputId}
                        name={field.name}
                        value={formData[field.name]}
                        onChange={handleChange}
                        onBlur={handleBlur}
                        className={fieldError ? "input-error" : ""}
                        aria-invalid={Boolean(fieldError)}
                        aria-describedby={fieldError ? errorId : undefined}
                        disabled={loading}
                      >
                        {field.options.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={inputId}
                        name={field.name}
                        type={field.type}
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        value={formData[field.name]}
                        onChange={handleChange}
                        onBlur={handleBlur}
                        placeholder={field.placeholder}
                        className={fieldError ? "input-error" : ""}
                        aria-invalid={Boolean(fieldError)}
                        aria-describedby={fieldError ? errorId : undefined}
                        disabled={loading}
                      />
                    )}
                    {fieldError ? (
                      <span id={errorId} className="field-error" role="alert">
                        {fieldError}
                      </span>
                    ) : (
                      <span className="field-hint">{field.hint}</span>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="form-actions">
              <button
                type="submit"
                className="btn btn-primary"
                disabled={loading}
              >
                {loading && <span className="spinner" aria-hidden="true" />}
                {loading ? "Predicting..." : "Predict CKD"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleReset}
                disabled={loading}
              >
                Reset Inputs
              </button>
            </div>
          </form>
        </section>

        <ResultCard
          title="CKD Result"
          result={result}
          loading={loading}
          error={error}
        />
      </div>
    </div>
  );
}

export default CKD;
