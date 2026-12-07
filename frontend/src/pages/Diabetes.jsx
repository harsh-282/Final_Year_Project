import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Configurable Diabetes input specification.
 * Keep field definitions editable until the final Diabetes dataset and
 * preprocessing pipeline are verified. Do not enforce unverified clinical ranges.
 */
const DIABETES_INPUT_FIELDS = [
  {
    name: "pregnancies",
    label: "Pregnancies Count",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Configurable demographic/history feature",
  },
  {
    name: "glucose",
    label: "Plasma Glucose Concentration",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "diastolic_bp",
    label: "Diastolic Blood Pressure",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "skin_thickness",
    label: "Triceps Skin Fold Thickness",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "serum_insulin",
    label: "2-Hour Serum Insulin",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "bmi",
    label: "Body Mass Index (BMI)",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Configurable anthropometric feature",
  },
  {
    name: "diabetes_pedigree",
    label: "Diabetes Pedigree Function",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Configurable hereditary score feature",
  },
  {
    name: "patient_age",
    label: "Age",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Configurable field (years)",
  },
];

const INITIAL_FORM_STATE = DIABETES_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

function Diabetes() {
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
      const data = await submitDiseasePrediction("diabetes", formData);
      setResult(data);
    } catch (err) {
      setError(
        err.response?.data?.error ||
          "Unable to reach /api/diabetes/predict. Ensure the Flask backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <h1>Diabetes Prediction Module</h1>
        <p>
          Independent metabolic screening workspace connected to{" "}
          <code>POST /api/diabetes/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Configurable Schema Notice:</strong> Input specifications below
        are placeholders pending verification of the final Diabetes dataset and
        feature columns. No clinical ranges or medical validity are claimed.
      </div>

      <div className="module-layout">
        <section className="surface-card">
          <h2 style={{ fontSize: "1.15rem", marginBottom: "16px" }}>
            Metabolic Feature Inputs
          </h2>

          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              {DIABETES_INPUT_FIELDS.map((field) => (
                <div key={field.name} className="form-field">
                  <label htmlFor={`diabetes-${field.name}`}>
                    {field.label}
                  </label>
                  <input
                    id={`diabetes-${field.name}`}
                    name={field.name}
                    type={field.type}
                    step={field.step}
                    value={formData[field.name]}
                    onChange={handleChange}
                    placeholder={field.placeholder}
                  />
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
                {loading ? "Submitting..." : "Test Diabetes Prediction API"}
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
