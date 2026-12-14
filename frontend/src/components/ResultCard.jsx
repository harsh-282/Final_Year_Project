import { Link } from "react-router-dom";

function getPositiveRiskPercent(result) {
  if (!result || result.probability === null || result.probability === undefined) {
    return null;
  }
  const prob = result.probability;
  if (typeof prob === "number") {
    return Math.round(prob * 1000) / 10;
  }
  if (typeof prob === "object") {
    const positiveKey = Object.keys(prob).find(
      (k) => !k.startsWith("no_") && !k.startsWith("not_")
    );
    const val = positiveKey ? prob[positiveKey] : Object.values(prob)[0];
    if (val !== undefined && val !== null) {
      return Math.round(Number(val) * 1000) / 10;
    }
  }
  return null;
}

function getRiskLevelClass(percent) {
  if (percent >= 65) return "is-high";
  if (percent >= 35) return "is-medium";
  return "is-low";
}

function getExplanationFeatures(explanation) {
  if (!explanation || typeof explanation !== "object") return [];
  if (Array.isArray(explanation.features)) return explanation.features;
  if (Array.isArray(explanation.top_features)) return explanation.top_features;
  return [];
}

/**
 * Common prediction result component shared across Heart Disease, Diabetes,
 * and Chronic Kidney Disease (CKD) modules.
 */
function ResultCard({ title, result, loading, error }) {
  const isPlaceholder =
    result && (result.prediction === null || result.prediction === undefined);

  const riskPercent = getPositiveRiskPercent(result);
  const xaiFeatures = getExplanationFeatures(result?.explanation);

  const formatValue = (value) => {
    if (value === null || value === undefined) {
      return "null (pending model integration)";
    }
    if (typeof value === "object") {
      return JSON.stringify(value);
    }
    return String(value);
  };

  const formatProbability = (probability) => {
    if (probability === null || probability === undefined) {
      return "null (pending model integration)";
    }
    if (typeof probability === "object") {
      return Object.entries(probability)
        .map(([k, v]) => `${k}: ${(Number(v) * 100).toFixed(2)}%`)
        .join(" | ");
    }
    return `${(Number(probability) * 100).toFixed(2)}%`;
  };

  return (
    <section className="surface-card result-card" aria-live="polite">
      <h2>{title || "Prediction Output"}</h2>

      {loading && (
        <div className="loading-state" role="status" aria-live="polite">
          <span className="spinner spinner-dark spinner-lg" aria-hidden="true" />
          <div>Running prediction request on Flask backend...</div>
        </div>
      )}

      {!loading && error && (
        <div className="api-error-banner" role="alert" style={{ marginBottom: 0 }}>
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
              <div className="api-error-title">API Error</div>
              <div className="api-error-message">{error}</div>
            </div>
          </div>
        </div>
      )}

      {!loading && !error && !result && (
        <div className="result-empty">
          Submit the input form to run the backend prediction API and inspect
          the response payload.
        </div>
      )}

      {!loading && !error && result && (
        <div>
          {isPlaceholder ? (
            <div className="notice-banner" style={{ marginBottom: "14px" }}>
              <strong>Placeholder API Active:</strong> ML model inference is not
              yet attached. Values remain <code>null</code> until verified
              ensemble models are trained and saved.
            </div>
          ) : (
            <div className="notice-banner" style={{ marginBottom: "14px" }}>
              <strong>Academic Research Output:</strong>{" "}
              {result.message || "Prediction generated."} This is a prototype ML
              prediction, not a confirmed medical diagnosis.
            </div>
          )}

          {!isPlaceholder && riskPercent !== null && (
            <div className="risk-meter">
              <div className="risk-meter-header">
                <strong>Positive Class Risk Probability</strong>
                <span style={{ fontWeight: 700 }}>{riskPercent.toFixed(1)}%</span>
              </div>
              <div className="risk-meter-track">
                <div
                  className={`risk-meter-fill ${getRiskLevelClass(riskPercent)}`}
                  style={{ width: `${Math.min(100, Math.max(0, riskPercent))}%` }}
                />
              </div>
            </div>
          )}

          <div className="result-kv-list">
            <div className="result-kv-item">
              <span className="result-kv-key">disease</span>
              <span className="result-kv-val">{formatValue(result.disease)}</span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">prediction</span>
              <span className="result-kv-val">
                {result.prediction_label
                  ? `${result.prediction} (${result.prediction_label})`
                  : formatValue(result.prediction)}
              </span>
            </div>
            <div className="result-kv-item">
              <span className="result-kv-key">probability</span>
              <span className="result-kv-val">
                {formatProbability(result.probability)}
              </span>
            </div>
            {result.model_name !== undefined && (
              <div className="result-kv-item">
                <span className="result-kv-key">model_name</span>
                <span className="result-kv-val">
                  {formatValue(result.model_name)}
                </span>
              </div>
            )}
          </div>

          {xaiFeatures.length > 0 && (
            <div className="xai-section">
              <div className="xai-header">
                <span className="xai-title">Top Feature Contributions</span>
                <span className="badge badge-disease">
                  {result.explanation?.method || "XAI"}
                </span>
              </div>
              <div className="xai-cards">
                {xaiFeatures.map((item, idx) => {
                  const rawScore =
                    item.contribution !== undefined
                      ? Number(item.contribution)
                      : Number(item.impact ?? 0);
                  const isPositive =
                    item.direction === "positive" || rawScore >= 0;
                  const sign = rawScore >= 0 ? "+" : "";

                  return (
                    <div key={`${item.feature}-${idx}`} className="xai-card">
                      <div>
                        <div className="xai-feature-name">{item.feature}</div>
                        <div className="xai-feature-val">
                          Input: {String(item.value)}
                        </div>
                      </div>
                      <span
                        className={`xai-impact ${
                          isPositive ? "is-positive" : "is-negative"
                        }`}
                      >
                        {sign}
                        {rawScore.toFixed(4)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
            Raw API Response
          </div>
          <pre className="json-preview">{JSON.stringify(result, null, 2)}</pre>

          {!isPlaceholder && (
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "10px",
                marginTop: "14px",
                paddingTop: "12px",
                borderTop: "1px solid var(--border-color)",
                fontSize: "0.84rem",
              }}
            >
              <span style={{ color: "var(--text-secondary)" }}>
                {result.saved_to_history
                  ? "Saved to MongoDB Prediction History."
                  : "MongoDB offline — prediction not persisted."}
              </span>
              <Link
                to="/history"
                style={{ color: "var(--primary)", fontWeight: 600 }}
              >
                View Prediction History →
              </Link>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

export default ResultCard;
