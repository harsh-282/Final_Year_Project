import { Link } from "react-router-dom";

/**
 * Reusable dashboard card representing an independent chronic disease module.
 */
function DiseaseCard({ code, title, description, endpoint, routePath, status }) {
  return (
    <article className="surface-card disease-card">
      <div>
        <div className="disease-card-top">
          <div className="disease-icon">{code}</div>
          <span className="module-tag">{status}</span>
        </div>
        <h3>{title}</h3>
        <p>{description}</p>
      </div>

      <div style={{ display: "grid", gap: "12px" }}>
        <div className="endpoint-preview">POST {endpoint}</div>
        <Link to={routePath} className="btn btn-primary">
          Open {title} Module
        </Link>
      </div>
    </article>
  );
}

export default DiseaseCard;
