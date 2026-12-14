import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Exact verified Cleveland Heart Disease feature specification (13 features)
 * matching `heart_preprocessing_config.json` and `heart_model.joblib`.
 */
const HEART_INPUT_FIELDS = [
  {
    name: "age",
    label: "Age",
    unit: "Years",
    type: "number",
    min: 1,
    max: 120,
    step: "1",
    integerOnly: true,
    placeholder: "e.g. 54",
    hint: "Patient age in years (1–120)",
  },
  {
    name: "sex",
    label: "Biological Sex",
    unit: "Code",
    type: "select",
    options: [
      { value: "", label: "Select sex" },
      { value: "1", label: "Male (1)" },
      { value: "0", label: "Female (0)" },
    ],
    hint: "1 = Male, 0 = Female",
  },
  {
    name: "cp",
    label: "Chest Pain Type",
    unit: "1–4",
    type: "select",
    options: [
      { value: "", label: "Select chest pain type" },
      { value: "1", label: "Typical Angina (1)" },
      { value: "2", label: "Atypical Angina (2)" },
      { value: "3", label: "Non-Anginal Pain (3)" },
      { value: "4", label: "Asymptomatic (4)" },
    ],
    hint: "Cleveland chest pain classification",
  },
  {
    name: "trestbps",
    label: "Resting Blood Pressure",
    unit: "mmHg",
    type: "number",
    min: 40,
    max: 300,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 130",
    hint: "Resting blood pressure on admission (40–300 mmHg)",
  },
  {
    name: "chol",
    label: "Serum Cholesterol",
    unit: "mg/dL",
    type: "number",
    min: 50,
    max: 700,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 245",
    hint: "Serum cholesterol in mg/dL (50–700)",
  },
  {
    name: "fbs",
    label: "Fasting Blood Sugar > 120 mg/dL",
    unit: "0 / 1",
    type: "select",
    options: [
      { value: "", label: "Select fasting blood sugar" },
      { value: "0", label: "False ≤ 120 mg/dL (0)" },
      { value: "1", label: "True > 120 mg/dL (1)" },
    ],
    hint: "1 = > 120 mg/dL, 0 = ≤ 120 mg/dL",
  },
  {
    name: "restecg",
    label: "Resting ECG Result",
    unit: "0–2",
    type: "select",
    options: [
      { value: "", label: "Select resting ECG" },
      { value: "0", label: "Normal (0)" },
      { value: "1", label: "ST-T Wave Abnormality (1)" },
      { value: "2", label: "Left Ventricular Hypertrophy (2)" },
    ],
    hint: "Resting electrocardiographic result",
  },
  {
    name: "thalach",
    label: "Maximum Heart Rate Achieved",
    unit: "bpm",
    type: "number",
    min: 40,
    max: 250,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 150",
    hint: "Peak exercise heart rate (40–250 bpm)",
  },
  {
    name: "exang",
    label: "Exercise-Induced Angina",
    unit: "0 / 1",
    type: "select",
    options: [
      { value: "", label: "Select exercise angina" },
      { value: "0", label: "No (0)" },
      { value: "1", label: "Yes (1)" },
    ],
    hint: "Chest pain triggered by exercise",
  },
  {
    name: "oldpeak",
    label: "ST Depression (Oldpeak)",
    unit: "mm",
    type: "number",
    min: 0,
    max: 10,
    step: "0.1",
    integerOnly: false,
    placeholder: "e.g. 1.4",
    hint: "Exercise-induced ST depression relative to rest (0–10)",
  },
  {
    name: "slope",
    label: "Peak Exercise ST Slope",
    unit: "1–3",
    type: "select",
    options: [
      { value: "", label: "Select ST slope" },
      { value: "1", label: "Upsloping (1)" },
      { value: "2", label: "Flat (2)" },
      { value: "3", label: "Downsloping (3)" },
    ],
    hint: "Slope of peak exercise ST segment",
  },
  {
    name: "ca",
    label: "Major Vessels Colored (Fluoroscopy)",
    unit: "0–3",
    type: "select",
    options: [
      { value: "", label: "Select vessel count" },
      { value: "0", label: "0 vessels" },
      { value: "1", label: "1 vessel" },
      { value: "2", label: "2 vessels" },
      { value: "3", label: "3 vessels" },
    ],
    hint: "Number of major vessels colored by fluoroscopy (0–3)",
  },
  {
    name: "thal",
    label: "Thalassemia Defect Status",
    unit: "3 / 6 / 7",
    type: "select",
    options: [
      { value: "", label: "Select thalassemia status" },
      { value: "3", label: "Normal (3)" },
      { value: "6", label: "Fixed Defect (6)" },
      { value: "7", label: "Reversible Defect (7)" },
    ],
    hint: "Thalassemia scan classification",
  },
];

const INITIAL_FORM_STATE = HEART_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

const SAMPLE_HIGH_RISK = {
  age: "62",
  sex: "1",
  cp: "4",
  trestbps: "148",
  chol: "270",
  fbs: "0",
  restecg: "2",
  thalach: "125",
  exang: "1",
  oldpeak: "2.4",
  slope: "2",
  ca: "2",
  thal: "7",
};

function validateField(field, rawValue) {
  const trimmed = String(rawValue ?? "").trim();
  if (trimmed === "") {
    return `${field.label} is required.`;
  }

  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return `${field.label} must be a valid finite number.`;
  }

  if (field.type === "select") {
    const allowed = field.options
      .map((opt) => opt.value)
      .filter((val) => val !== "");
    if (!allowed.includes(trimmed)) {
      return `Please select a valid option for ${field.label}.`;
    }
    return "";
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
    return "Unable to reach POST /api/heart/predict. Ensure the Flask backend is running on http://localhost:5000.";
  }
  return `Unexpected server error (HTTP ${err.response.status}).`;
}

function HeartDisease() {
  const [formData, setFormData] = useState(INITIAL_FORM_STATE);
  const [fieldErrors, setFieldErrors] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((prev) => ({ ...prev, [name]: value }));

    if (fieldErrors[name]) {
      const fieldSpec = HEART_INPUT_FIELDS.find((f) => f.name === name);
      const nextErr = fieldSpec ? validateField(fieldSpec, value) : "";
      setFieldErrors((prev) => ({ ...prev, [name]: nextErr }));
    }
  };

  const handleBlur = (event) => {
    const { name, value } = event.target;
    const fieldSpec = HEART_INPUT_FIELDS.find((f) => f.name === name);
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
    setFormData(SAMPLE_HIGH_RISK);
    setFieldErrors({});
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    const nextErrors = {};
    const numericPayload = {};

    for (const field of HEART_INPUT_FIELDS) {
      const errMsg = validateField(field, formData[field.name]);
      if (errMsg) {
        nextErrors[field.name] = errMsg;
      } else {
        numericPayload[field.name] = Number(String(formData[field.name]).trim());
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
      const data = await submitDiseasePrediction("heart", numericPayload);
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
        <h1>Heart Disease Prediction Module</h1>
        <p>
          Cleveland Heart Disease screening workspace connected to{" "}
          <code>POST /api/heart/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Research Prototype Notice:</strong> Predictions are generated by
        the trained Cleveland Heart Disease ML pipeline for academic evaluation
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
              Verified Cleveland Cardiovascular Features (13)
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
              {HEART_INPUT_FIELDS.map((field) => {
                const fieldError = fieldErrors[field.name];
                const inputId = `heart-${field.name}`;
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
                {loading ? "Predicting..." : "Predict Heart Disease"}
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
          title="Heart Disease Result"
          result={result}
          loading={loading}
          error={error}
        />
      </div>
    </div>
  );
}

export default HeartDisease;
