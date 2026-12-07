function About() {
  return (
    <div className="container">
      <div className="page-header">
        <h1>About the Framework</h1>
        <p>
          An AI-Assisted Clinical Decision Support Framework Using Ensemble ML
          for Chronic Disease Prediction — Final-Year B.Tech Artificial
          Intelligence and Data Science Project.
        </p>
      </div>

      <div className="about-grid">
        <section className="surface-card">
          <h2 style={{ fontSize: "1.12rem", marginBottom: "10px" }}>
            Project Objective
          </h2>
          <p style={{ color: "var(--text-secondary)", fontSize: "0.94rem" }}>
            Build a modular, research-driven decision support application
            covering Heart Disease, Diabetes, and Chronic Kidney Disease (CKD).
            Each disease module is developed independently with its own dataset
            preprocessing, ensemble machine learning pipeline, and explainability
            layer before full system integration.
          </p>
        </section>

        <section className="surface-card">
          <h2 style={{ fontSize: "1.12rem", marginBottom: "10px" }}>
            Planned Technology Stack
          </h2>
          <ul className="about-list">
            <li>
              <strong>Frontend:</strong> React, Vite, React Router, Axios, CSS
            </li>
            <li>
              <strong>Backend:</strong> Python, Flask, Flask-CORS
            </li>
            <li>
              <strong>Machine Learning:</strong> Pandas, NumPy, Scikit-learn,
              XGBoost, Joblib
            </li>
            <li>
              <strong>Explainable AI (XAI):</strong> SHAP and LIME
            </li>
            <li>
              <strong>Database:</strong> MongoDB Atlas with PyMongo
            </li>
          </ul>
        </section>

        <section className="surface-card">
          <h2 style={{ fontSize: "1.12rem", marginBottom: "10px" }}>
            Modular Architecture Principles
          </h2>
          <ul className="about-list">
            <li>
              Independent ML directories and Flask route/controller modules per
              disease.
            </li>
            <li>
              Standardized JSON API prediction contract across all modules.
            </li>
            <li>
              Environment-based configuration with graceful degradation when
              MongoDB is offline.
            </li>
            <li>
              Designed to train and serve lightweight tabular models on standard
              laptop CPUs without a dedicated GPU.
            </li>
          </ul>
        </section>
      </div>

      <section className="surface-card" style={{ marginTop: "20px" }}>
        <h2 style={{ fontSize: "1.12rem", marginBottom: "8px" }}>
          Academic &amp; Clinical Disclaimer
        </h2>
        <p style={{ color: "var(--text-secondary)", fontSize: "0.93rem" }}>
          This software is a final-year academic research prototype. Input
          schemas are configurable pending dataset verification, and placeholder
          endpoints currently return <code>null</code> prediction values until
          validated models are trained. It is not a certified medical device and
          must not be used for clinical diagnosis or treatment decisions.
        </p>
      </section>
    </div>
  );
}

export default About;
