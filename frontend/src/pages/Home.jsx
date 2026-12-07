import { useEffect, useState } from "react";
import DiseaseCard from "../components/DiseaseCard";
import { fetchHealthStatus } from "../services/api";

const DISEASE_MODULES = [
  {
    code: "HD",
    title: "Heart Disease Prediction",
    description:
      "Independent cardiovascular risk assessment module with its own feature schema, preprocessing pipeline, and dedicated prediction endpoint.",
    endpoint: "/api/heart/predict",
    routePath: "/heart-disease",
    status: "Starter Module",
  },
  {
    code: "DM",
    title: "Diabetes Prediction",
    description:
      "Independent metabolic screening module designed for dataset-verified glycemic features, ensemble modeling, and explainable outputs.",
    endpoint: "/api/diabetes/predict",
    routePath: "/diabetes",
    status: "Starter Module",
  },
  {
    code: "CKD",
    title: "Chronic Kidney Disease Prediction",
    description:
      "Independent renal function analysis module supporting heterogeneous clinical attributes, imputation pipelines, and SHAP/LIME explanations.",
    endpoint: "/api/ckd/predict",
    routePath: "/ckd",
    status: "Starter Module",
  },
];

function Home() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    let active = true;
    fetchHealthStatus()
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (active) {
          setHealthError(true);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="container">
      <section className="hero-card">
        <div className="hero-badge">B.Tech AI &amp; Data Science — Modular Research Framework</div>
        <h1>
          An AI-Assisted Clinical Decision Support Framework Using Ensemble ML
          for Chronic Disease Prediction
        </h1>
        <p>
          A modular full-stack research platform supporting three independent
          chronic disease prediction modules—Heart Disease, Diabetes, and
          Chronic Kidney Disease (CKD). Each module maintains its own dataset
          pipeline, ensemble ML artifacts, and backend controller before
          integration into a unified explainable decision support system.
        </p>

        <div className="status-strip">
          <div className="status-pill">
            <span
              className={`status-dot ${
                health ? "online" : healthError ? "warn" : ""
              }`}
            />
            <span>
              Backend API:{" "}
              {health
                ? "Connected (/api/health)"
                : healthError
                  ? "Offline (start Flask server on port 5000)"
                  : "Checking..."}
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
              {health?.database?.connected
                ? `Connected (${health.database.database})`
                : health?.database?.configured
                  ? "Configured (not connected)"
                  : "Optional / Not configured"}
            </span>
          </div>
        </div>
      </section>

      <section>
        <div className="section-header">
          <h2>Chronic Disease Modules</h2>
          <span>3 independent modules ready for parallel development</span>
        </div>

        <div className="card-grid">
          {DISEASE_MODULES.map((module) => (
            <DiseaseCard key={module.routePath} {...module} />
          ))}
        </div>
      </section>
    </div>
  );
}

export default Home;
