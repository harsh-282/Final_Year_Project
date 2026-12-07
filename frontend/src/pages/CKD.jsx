import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Configurable Chronic Kidney Disease (CKD) input specification.
 * Keep field definitions editable until the final CKD dataset and
 * preprocessing pipeline are verified. Do not enforce unverified clinical ranges.
 */
const CKD_INPUT_FIELDS = [
  {
    name: "specific_gravity",
    label: "Urine Specific Gravity",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "albumin",
    label: "Albumin Level",
    type: "text",
    placeholder: "Enter dataset level/code",
    hint: "Configurable renal feature",
  },
  {
    name: "urine_sugar",
    label: "Urine Sugar Level",
    type: "text",
    placeholder: "Enter dataset level/code",
    hint: "Configurable renal feature",
  },
  {
    name: "blood_glucose_random",
    label: "Random Blood Glucose",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "blood_urea",
    label: "Blood Urea",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "serum_creatinine",
    label: "Serum Creatinine",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "hemoglobin",
    label: "Hemoglobin",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "packed_cell_volume",
    label: "Packed Cell Volume",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Configurable hematology feature",
  },
  {
    name: "hypertension",
    label: "Hypertension History",
    type: "select",
    options: [
      { value: "", label: "Select placeholder option" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "Configurable binary feature",
  },
  {
    name: "diabetes_mellitus",
    label: "Diabetes Mellitus History",
    type: "select",
    options: [
      { value: "", label: "Select placeholder option" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "Configurable binary feature",
  },
];

const INITIAL_FORM_STATE = CKD_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

function CKD() {
  const [formData, setFormData] = useState(INITIAL_FORM_STATE);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (event) => {
    const { name, value } = event.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  const handleReset = () => {
    setFormData(INITIAL_FORM_STATE);
    setResult(null);
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError("");

    try {
      const data = await submitDiseasePrediction("ckd", formData);
      setResult(data);
    } catch (err) {
      setError(
        err.response?.data?.error ||
          "Unable to reach /api/ckd/predict. Ensure the Flask backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <h1>Chronic Kidney Disease (CKD) Prediction Module</h1>
        <p>
          Independent renal assessment workspace connected to{" "}
          <code>POST /api/ckd/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Configurable Schema Notice:</strong> Input specifications below
        are placeholders pending verification of the final CKD dataset and
        feature columns. No clinical ranges or medical validity are claimed.
      </div>

      <div className="module-layout">
        <section className="surface-card">
          <h2 style={{ fontSize: "1.15rem", marginBottom: "16px" }}>
            Renal &amp; Hematology Feature Inputs
          </h2>

          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              {CKD_INPUT_FIELDS.map((field) => (
                <div key={field.name} className="form-field">
                  <label htmlFor={`ckd-${field.name}`}>{field.label}</label>
                  {field.type === "select" ? (
                    <select
                      id={`ckd-${field.name}`}
                      name={field.name}
                      value={formData[field.name]}
                      onChange={handleChange}
                    >
                      {field.options.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id={`ckd-${field.name}`}
                      name={field.name}
                      type={field.type}
                      step={field.step}
                      value={formData[field.name]}
                      onChange={handleChange}
                      placeholder={field.placeholder}
                    />
                  )}
                  <span className="field-hint">{field.hint}</span>
                </div>
              ))}
            </div>

            <div className="form-actions">
              <button
                type="submit"
                className="btn btn-primary"
                disabled={loading}
              >
                {loading ? "Submitting..." : "Test CKD Prediction API"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleReset}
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
