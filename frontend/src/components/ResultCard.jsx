/**
 * Common prediction result component shared across Heart Disease, Diabetes,
 * and Chronic Kidney Disease (CKD) modules.
 */
function ResultCard({ title, result, loading, error }) {
  const formatValue = (value) => {
    if (value === null || value === undefined) {
      return "null (pending model integration)";
    }
    if (typeof value === "object") {
      return JSON.stringify(value);
    }
    return String(value);
  };

  return (
    <section className="surface-card result-card" aria-live="polite">
      <h2>{title || "Prediction Output"}</h2>

      {loading && (
        <div className="result-empty">
          Sending configurable feature payload to Flask backend...
        </div>
      )}

      {!loading && error && <div className="result-error">{error}</div>}

      {!loading && !error && !result && (
        <div className="result-empty">
          Submit the configurable input form to test the backend API contract
          and inspect the standardized response payload.
        </div>
      )}

      {!loading && !error && result && (
        <div>
          <div className="notice-banner" style={{ marginBottom: "14px" }}>
            <strong>Placeholder API Active:</strong> ML model inference is not
            yet attached. Values remain <code>null</code> until verified
            ensemble models are trained and saved.
          </div>

          <div className="result-kv-list">
            <div className="result-kv-item">
              <span className="result-kv-key">success</span>
              <span className="result-kv-val">{String(result.success)}</span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">disease</span>
              <span className="result-kv-val">{formatValue(result.disease)}</span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">prediction</span>
              <span className="result-kv-val">
                {formatValue(result.prediction)}
              </span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">probability</span>
              <span className="result-kv-val">
                {formatValue(result.probability)}
              </span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">model_name</span>
              <span className="result-kv-val">
                {formatValue(result.model_name)}
              </span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">explanation</span>
              <span className="result-kv-val">
                {formatValue(result.explanation)}
              </span>
            </div>
          </div>

          <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Raw API Response
          </div>
          <pre className="json-preview">{JSON.stringify(result, null, 2)}</pre>
        </div>
      )}
    </section>
  );
}

export default ResultCard;
