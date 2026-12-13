import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchPredictionHistory } from "../services/api";

const DISEASE_FILTER_OPTIONS = [
  { value: "", label: "All Diseases" },
  { value: "diabetes", label: "Diabetes" },
  { value: "heart_disease", label: "Heart Disease" },
  { value: "ckd", label: "Chronic Kidney Disease (CKD)" },
];

const LIMIT_OPTIONS = [10, 20, 50, 100];

const DISEASE_LABELS = {
  diabetes: "Diabetes",
  heart_disease: "Heart Disease",
  ckd: "CKD",
};

function formatTimestamp(isoString) {
  if (!isoString) return "—";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return String(isoString);
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatProbability(probability) {
  if (probability === null || probability === undefined) return "—";
  if (typeof probability === "object") {
    return Object.entries(probability)
      .map(([k, v]) => `${k}: ${(Number(v) * 100).toFixed(1)}%`)
      .join(", ");
  }
  const num = Number(probability);
  if (Number.isNaN(num)) return String(probability);
  return `${(num * 100).toFixed(1)}%`;
}

function formatPredictionBadge(prediction) {
  if (prediction === 1 || prediction === "1" || prediction === true) {
    return { label: "Positive (1)", className: "badge badge-risk-high" };
  }
  if (prediction === 0 || prediction === "0" || prediction === false) {
    return { label: "Negative (0)", className: "badge badge-risk-low" };
  }
  if (prediction === null || prediction === undefined) {
    return { label: "Pending", className: "badge badge-neutral" };
  }
  return { label: String(prediction), className: "badge badge-neutral" };
}

function formatApiError(err) {
  if (err.response?.data?.error) {
    return err.response.data.error;
  }
  if (err.code === "ECONNABORTED") {
    return "Request timed out while fetching prediction history.";
  }
  if (err.code === "ERR_NETWORK" || !err.response) {
    return "Unable to reach GET /api/history. Ensure the Flask backend is running on http://localhost:5000.";
  }
  return `Unexpected server error (HTTP ${err.response.status}).`;
}

function History() {
  const [diseaseFilter, setDiseaseFilter] = useState("");
  const [limit, setLimit] = useState(20);
  const [history, setHistory] = useState([]);
  const [dbStatus, setDbStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const data = await fetchPredictionHistory(diseaseFilter, limit);
      setHistory(Array.isArray(data.history) ? data.history : []);
      setDbStatus(data.database || null);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoading(false);
    }
  }, [diseaseFilter, limit]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  return (
    <div className="container">
      <div className="page-header">
        <h1>Prediction History</h1>
        <p>
          Audit log of recent chronic disease predictions retrieved from{" "}
          <code>GET /api/history</code>.
        </p>
      </div>

      {dbStatus && (
        <div
          className={`db-status-banner ${
            dbStatus.connected ? "is-connected" : "is-offline"
          }`}
          role="status"
        >
          <div>
            <strong>MongoDB Status:</strong>{" "}
            {dbStatus.connected
              ? `Connected (${dbStatus.database || "clinical_decision_support"})`
              : dbStatus.message || "MongoDB is not connected."}
          </div>
          <span>
            Showing <strong>{history.length}</strong> record
            {history.length === 1 ? "" : "s"}
          </span>
        </div>
      )}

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
              <div className="api-error-title">Failed to Load History</div>
              <div className="api-error-message">{error}</div>
            </div>
          </div>
          <div className="api-error-actions">
            <button
              type="button"
              className="btn-error-dismiss"
              onClick={loadHistory}
              disabled={loading}
            >
              Retry
            </button>
          </div>
        </div>
      )}

      <section className="surface-card">
        <div className="history-controls">
          <div className="history-filters">
            <label htmlFor="history-disease-filter" className="field-hint">
              Disease:
            </label>
            <select
              id="history-disease-filter"
              className="history-select"
              value={diseaseFilter}
              onChange={(e) => setDiseaseFilter(e.target.value)}
              disabled={loading}
            >
              {DISEASE_FILTER_OPTIONS.map((opt) => (
                <option key={opt.value || "all"} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>

            <label htmlFor="history-limit-filter" className="field-hint">
              Limit:
            </label>
            <select
              id="history-limit-filter"
              className="history-select"
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
              disabled={loading}
            >
              {LIMIT_OPTIONS.map((val) => (
                <option key={val} value={val}>
                  {val} records
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={loadHistory}
            disabled={loading}
          >
            {loading && (
              <span className="spinner spinner-dark" aria-hidden="true" />
            )}
            {loading ? "Refreshing..." : "Refresh History"}
          </button>
        </div>

        {loading && (
          <div className="loading-state" role="status" aria-live="polite">
            <span
              className="spinner spinner-dark spinner-lg"
              aria-hidden="true"
            />
            <div>Loading prediction records from /api/history...</div>
          </div>
        )}

        {!loading && !error && history.length === 0 && (
          <div className="result-empty">
            <p style={{ marginBottom: "10px" }}>
              {dbStatus && !dbStatus.connected
                ? "No prediction history available because MongoDB Atlas is currently offline or unconfigured."
                : "No prediction records found for the selected filter."}
            </p>
            <Link to="/diabetes" className="btn btn-primary">
              Run a Diabetes Prediction
            </Link>
          </div>
        )}

        {!loading && history.length > 0 && (
          <div className="history-table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Disease</th>
                  <th>Prediction</th>
                  <th>Probability</th>
                  <th>Model</th>
                  <th>Input Features</th>
                </tr>
              </thead>
              <tbody>
                {history.map((record, index) => {
                  const predBadge = formatPredictionBadge(record.prediction);
                  const features =
                    record.input_features &&
                    typeof record.input_features === "object"
                      ? Object.entries(record.input_features)
                      : [];

                  return (
                    <tr key={record._id || `${record.created_at}-${index}`}>
                      <td style={{ whiteSpace: "nowrap" }}>
                        {formatTimestamp(record.created_at)}
                      </td>
                      <td>
                        <span className="badge badge-disease">
                          {DISEASE_LABELS[record.disease] ||
                            record.disease ||
                            "Unknown"}
                        </span>
                      </td>
                      <td>
                        <span className={predBadge.className}>
                          {predBadge.label}
                        </span>
                      </td>
                      <td style={{ whiteSpace: "nowrap", fontWeight: 600 }}>
                        {formatProbability(record.probability)}
                      </td>
                      <td>{record.model_name || "—"}</td>
                      <td>
                        {features.length > 0 ? (
                          <div className="history-features-list">
                            {features.map(([key, val]) => (
                              <span key={key} className="history-feature-chip">
                                {key}: {String(val)}
                              </span>
                            ))}
                          </div>
                        ) : (
                          "—"
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default History;
