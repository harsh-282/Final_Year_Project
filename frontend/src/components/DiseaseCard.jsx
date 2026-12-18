import { Link } from "react-router-dom";

/**
 * Reusable dashboard card representing an independent chronic disease module.
 */
function DiseaseCard({
  code,
  title,
  description,
  endpoint,
  routePath,
  status,
  featureCount,
  modelLabel,
  accent = "teal",
}) {
  return (
    <article className={`surface-card disease-card disease-card--${accent}`}>
      <div>
        <div className="disease-card-top">
          <div className={`disease-icon disease-icon--${accent}`}>{code}</div>
          <span className="module-tag">{status}</span>
        </div>
        <h3>{title}</h3>
        <p>{description}</p>
        {(featureCount || modelLabel) && (
          <div className="disease-meta-row">
            {featureCount && (
              <span className="disease-meta-chip">{featureCount}</span>
            )}
            {modelLabel && (
              <span className="disease-meta-chip">{modelLabel}</span>
            )}
          </div>
        )}
      </div>

      <div className="disease-card-footer">
        <div className="endpoint-preview">POST {endpoint}</div>
        <Link to={routePath} className="btn btn-primary">
          Open {title}
        </Link>
      </div>
    </article>
  );
}

export default DiseaseCard;
