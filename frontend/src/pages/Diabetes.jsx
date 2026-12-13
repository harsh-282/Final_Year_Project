import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Exact verified PIMA Indians Diabetes feature specification matching
 * `machine_learning/diabetes/DIABETES_FEATURE_SCHEMA.md` and the trained
 * model's 8 expected feature names in exact order.
 */
const DIABETES_INPUT_FIELDS = [
  {
    name: "Pregnancies",
    label: "Pregnancies",
    unit: "Count",
    type: "number",
    min: 0,
    max: 20,
    step: "1",
    integerOnly: true,
    placeholder: "e.g. 2",
    hint: "Number of times pregnant (0–20)",
  },
  {
    name: "Glucose",
    label: "Plasma Glucose Concentration",
    unit: "mg/dL",
    type: "number",
    min: 0,
    max: 500,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 120",
    hint: "2-hour oral glucose tolerance test (0 = unrecorded)",
  },
  {
    name: "BloodPressure",
    label: "Diastolic Blood Pressure",
    unit: "mmHg",
    type: "number",
    min: 0,
    max: 250,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 72",
    hint: "Diastolic blood pressure in mmHg (0 = unrecorded)",
  },
  {
    name: "SkinThickness",
    label: "Triceps Skinfold Thickness",
    unit: "mm",
    type: "number",
    min: 0,
    max: 120,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 23",
    hint: "Triceps skinfold thickness in mm (0 = unrecorded)",
  },
  {
    name: "Insulin",
    label: "2-Hour Serum Insulin",
    unit: "μU/mL",
    type: "number",
    min: 0,
    max: 1000,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 94",
    hint: "2-hour serum insulin in μU/mL (0 = unrecorded)",
  },
  {
    name: "BMI",
    label: "Body Mass Index (BMI)",
    unit: "kg/m²",
    type: "number",
    min: 0,
    max: 100,
    step: "any",
    integerOnly: false,
    placeholder: "e.g. 28.5",
    hint: "Weight in kg / (height in m)² (0 = unrecorded)",
  },
  {
    name: "DiabetesPedigreeFunction",
    label: "Diabetes Pedigree Function",
    unit: "Unitless",
    type: "number",
    min: 0,
    max: 3.0,
    step: "0.001",
    integerOnly: false,
    placeholder: "e.g. 0.472",
    hint: "Genetic diabetes likelihood score (0.000–3.000)",
  },
  {
    name: "Age",
    label: "Age",
    unit: "Years",
    type: "number",
    min: 1,
    max: 120,
    step: "1",
    integerOnly: true,
    placeholder: "e.g. 33",
    hint: "Age of the individual in years (1–120)",
  },
];

const INITIAL_FORM_STATE = DIABETES_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

const SAMPLE_HIGH_RISK = {
  Pregnancies: "6",
  Glucose: "168",
  BloodPressure: "74",
  SkinThickness: "35",
  Insulin: "175",
  BMI: "35.2",
  DiabetesPedigreeFunction: "0.627",
  Age: "48",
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
    return "Unable to reach POST /api/diabetes/predict. Ensure the Flask backend is running on http://localhost:5000.";
  }
  return `Unexpected server error (HTTP ${err.response.status}).`;
}

function Diabetes() {
  const [formData, setFormData] = useState(INITIAL_FORM_STATE);
  const [fieldErrors, setFieldErrors] = useState({});
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((prev) => ({ ...prev, [name]: value }));

    if (fieldErrors[name]) {
      const fieldSpec = DIABETES_INPUT_FIELDS.find((f) => f.name === name);
      const nextErr = fieldSpec ? validateField(fieldSpec, value) : "";
      setFieldErrors((prev) => ({ ...prev, [name]: nextErr }));
    }
  };

  const handleBlur = (event) => {
    const { name, value } = event.target;
    const fieldSpec = DIABETES_INPUT_FIELDS.find((f) => f.name === name);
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

    for (const field of DIABETES_INPUT_FIELDS) {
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
      const data = await submitDiseasePrediction("diabetes", numericPayload);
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
        <h1>Diabetes Prediction Module</h1>
        <p>
          PIMA Indians Diabetes screening workspace connected to{" "}
          <code>POST /api/diabetes/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Research Prototype Notice:</strong> Predictions are generated by
        the Diabetes ML pipeline for academic evaluation only and must not be
        used as confirmed medical diagnoses. Zero values in Glucose, Blood
        Pressure, Skin Thickness, Insulin, and BMI are treated as unrecorded
        measurements and imputed automatically.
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
              Verified PIMA Metabolic Features (8)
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
              {DIABETES_INPUT_FIELDS.map((field) => {
                const fieldError = fieldErrors[field.name];
                const inputId = `diabetes-${field.name}`;
                const errorId = `${inputId}-error`;

                return (
                  <div key={field.name} className="form-field">
                    <div className="field-label-row">
                      <label htmlFor={inputId}>{field.label}</label>
                      <span className="field-unit">{field.unit}</span>
                    </div>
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
                {loading ? "Predicting..." : "Predict Diabetes"}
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
          title="Diabetes Result"
          result={result}
          loading={loading}
          error={error}
        />
      </div>
    </div>
  );
}

export default Diabetes;
