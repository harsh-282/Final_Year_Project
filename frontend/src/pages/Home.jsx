import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import DiseaseCard from "../components/DiseaseCard";
import { fetchHealthStatus } from "../services/api";

const DISEASE_MODULES = [
  {
    code: "HD",
    accent: "rose",
    title: "Heart Disease Prediction",
    description:
      "Cardiovascular risk assessment using Cleveland clinical attributes, preprocessing pipeline, and dedicated prediction endpoint.",
    featureCount: "13 Cleveland Features",
    modelLabel: "Logistic Regression",
    endpoint: "/api/heart/predict",
    routePath: "/heart-disease",
    status: "Module Ready",
  },
  {
    code: "DM",
    accent: "blue",
    title: "Diabetes Prediction",
    description:
      "Metabolic screening module designed for verified PIMA glycemic features, ensemble modeling, and explainable outputs.",
    featureCount: "8 PIMA Features",
    modelLabel: "Random Forest + SHAP",
    endpoint: "/api/diabetes/predict",
    routePath: "/diabetes",
    status: "Module Ready",
  },
  {
    code: "CKD",
    accent: "teal",
    title: "Chronic Kidney Disease",
    description:
      "Renal function analysis supporting heterogeneous clinical attributes, imputation pipelines, and SHAP/LIME explanations.",
    featureCount: "24 Clinical Features",
    modelLabel: "Soft Voting Ensemble",
    endpoint: "/api/ckd/predict",
    routePath: "/ckd",
    status: "Module Ready",
  },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Clinical Feature Input",
    detail:
      "Dataset-verified patient forms with range checks and unit guidance for each chronic condition.",
  },
  {
    step: "02",
    title: "Ensemble ML Inference",
    detail:
      "Flask REST controllers route validated payloads through Logistic Regression, Random Forest, and XGBoost ensembles.",
  },
  {
    step: "03",
    title: "XAI & Atlas Audit Log",
    detail:
      "SHAP/LIME feature attributions highlight key clinical drivers while MongoDB Atlas persists prediction history.",
  },
];

function Home() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);
  const [checkingHealth, setCheckingHealth] = useState(true);

  const loadHealth = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const data = await fetchHealthStatus();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealth(null);
      setHealthError(true);
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
  }, [loadHealth]);

  return (
    <div className="container">
      <section className="hero-card">
        <div className="hero-badge">
          B.Tech AI &amp; Data Science — Clinical Decision Support
        </div>
        <h1>
          An AI-Assisted Clinical Decision Support Framework Using Ensemble ML
          for Chronic Disease Prediction
        </h1>
        <p>
          A modular full-stack research platform supporting three independent
          chronic disease prediction modules—Heart Disease, Diabetes, and
          Chronic Kidney Disease (CKD). Each module maintains its own dataset
          pipeline, ensemble ML artifacts, and backend controller integrated into
          a unified explainable decision support system.
        </p>

        <div className="hero-actions">
          <Link to="/diabetes" className="btn btn-primary">
            Start Diabetes Screening
          </Link>
          <Link to="/about" className="btn btn-secondary">
            Architecture &amp; Stack
          </Link>
        </div>

        <div className="status-strip">
          <div className="status-pill">
            <span
              className={`status-dot ${
                health ? "online" : healthError ? "warn" : ""
              }`}
            />
            <span>
              Backend API:{" "}
              {checkingHealth
                ? "Checking /api/health..."
                : health
                  ? "Connected (/api/health)"
                  : "Offline (start Flask on port 5000)"}
            </span>
          </div>

          <div className="status-pill">
            <span
              className={`status-dot ${
                health?.database?.connected ? "online" : "warn"
              }`}
            />
            <span>
              MongoDB Atlas:{" "}
              {checkingHealth
                ? "Checking..."
                : health?.database?.connected
                  ? `Connected (${health.database.database})`
                  : health?.database?.configured
                    ? "Configured (not connected)"
                    : "Not configured (optional offline mode)"}
            </span>
          </div>

          <button
            type="button"
            className="btn-refresh"
            onClick={loadHealth}
            disabled={checkingHealth}
          >
            {checkingHealth ? "Checking..." : "Re-check Status"}
          </button>
        </div>
      </section>

      <section className="home-section">
        <div className="section-header">
          <h2>Chronic Disease Modules</h2>
          <span>3 independent modules ready for clinical screening</span>
        </div>

        <div className="card-grid">
          {DISEASE_MODULES.map((module) => (
            <DiseaseCard key={module.routePath} {...module} />
          ))}
        </div>
      </section>

      <section className="home-section">
        <div className="section-header">
          <h2>System Pipeline Overview</h2>
          <span>End-to-end flow from clinical input to explainable output</span>
        </div>

        <div className="pipeline-grid">
          {PIPELINE_STEPS.map(({ step, title, detail }) => (
            <article key={step} className="surface-card pipeline-card">
              <div className="pipeline-step">{step}</div>
              <h3>{title}</h3>
              <p>{detail}</p>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}

export default Home;
