import { useState } from "react";
import ResultCard from "../components/ResultCard";
import { submitDiseasePrediction } from "../services/api";

/**
 * Configurable Heart Disease input specification.
 * Keep field definitions editable until the final Heart Disease dataset and
 * feature engineering pipeline are verified. Do not enforce unverified clinical ranges.
 */
const HEART_INPUT_FIELDS = [
  {
    name: "age",
    label: "Age",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Configurable field (years)",
  },
  {
    name: "sex",
    label: "Sex (Encoded)",
    type: "select",
    options: [
      { value: "", label: "Select placeholder option" },
      { value: "female", label: "Female" },
      { value: "male", label: "Male" },
    ],
    hint: "Encoding will match verified dataset",
  },
  {
    name: "chest_pain_type",
    label: "Chest Pain Type",
    type: "text",
    placeholder: "Dataset category code",
    hint: "Configurable categorical feature",
  },
  {
    name: "resting_blood_pressure",
    label: "Resting Blood Pressure",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "serum_cholesterol",
    label: "Serum Cholesterol",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "fasting_blood_sugar",
    label: "Fasting Blood Sugar Indicator",
    type: "text",
    placeholder: "Enter dataset indicator",
    hint: "Configurable feature",
  },
  {
    name: "resting_ecg",
    label: "Resting ECG Result",
    type: "text",
    placeholder: "Dataset category code",
    hint: "Configurable categorical feature",
  },
  {
    name: "max_heart_rate",
    label: "Maximum Heart Rate Achieved",
    type: "number",
    placeholder: "Enter numeric value",
    hint: "Pending dataset unit verification",
  },
  {
    name: "exercise_induced_angina",
    label: "Exercise Induced Angina",
    type: "select",
    options: [
      { value: "", label: "Select placeholder option" },
      { value: "no", label: "No" },
      { value: "yes", label: "Yes" },
    ],
    hint: "Configurable binary feature",
  },
  {
    name: "st_depression",
    label: "ST Depression (Oldpeak)",
    type: "number",
    step: "any",
    placeholder: "Enter numeric value",
    hint: "Pending dataset verification",
  },
];

const INITIAL_FORM_STATE = HEART_INPUT_FIELDS.reduce((acc, field) => {
  acc[field.name] = "";
  return acc;
}, {});

function HeartDisease() {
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
      const data = await submitDiseasePrediction("heart", formData);
      setResult(data);
    } catch (err) {
      setError(
        err.response?.data?.error ||
          "Unable to reach /api/heart/predict. Ensure the Flask backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="page-header">
        <h1>Heart Disease Prediction Module</h1>
        <p>
          Independent cardiovascular assessment workspace connected to{" "}
          <code>POST /api/heart/predict</code>.
        </p>
      </div>

      <div className="notice-banner">
        <strong>Configurable Schema Notice:</strong> Input specifications below
        are placeholders pending verification of the final Heart Disease dataset
        and feature columns. No clinical ranges or medical validity are claimed.
      </div>

      <div className="module-layout">
        <section className="surface-card">
          <h2 style={{ fontSize: "1.15rem", marginBottom: "16px" }}>
            Cardiovascular Feature Inputs
          </h2>

          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              {HEART_INPUT_FIELDS.map((field) => (
                <div key={field.name} className="form-field">
                  <label htmlFor={`heart-${field.name}`}>{field.label}</label>
                  {field.type === "select" ? (
                    <select
                      id={`heart-${field.name}`}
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
                      id={`heart-${field.name}`}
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
                {loading ? "Submitting..." : "Test Heart Prediction API"}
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
