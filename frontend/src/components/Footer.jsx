import { useState } from "react";
import { subscribeUpdates } from "../services/api";

function Footer() {
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [isError, setIsError] = useState(false);

  const handleSubscribe = async (e) => {
    e.preventDefault();
    setStatusMsg("");
    setIsError(false);
    setLoading(true);
    try {
      const data = await subscribeUpdates(email);
      setStatusMsg(data.message || "Subscribed successfully!");
      setEmail("");
    } catch (err) {
      setIsError(true);
      setStatusMsg(
        err.response?.data?.error ||
          "Subscription failed. Ensure Flask backend & SMTP are configured."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <footer className="footer">
      <div className="container footer-stack">
        <div className="footer-subscribe-card">
          <div>
            <div className="footer-subscribe-title">
              Subscribe to Clinical Research Updates
            </div>
            <div className="footer-subscribe-sub">
              Get model release notes and chronic disease screening updates from{" "}
              <code>chronicdiseaseprediction@gmail.com</code>
            </div>
          </div>

          <form onSubmit={handleSubscribe} className="footer-subscribe-form">
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="Enter your email address"
              aria-label="Email address for updates"
              required
              disabled={loading}
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Subscribing..." : "Subscribe"}
            </button>
          </form>

          {statusMsg && (
            <div
              className={`footer-subscribe-status ${
                isError ? "is-error" : "is-success"
              }`}
              role="status"
            >
              {statusMsg}
            </div>
          )}
        </div>

        <div className="footer-inner">
          <span>
            An AI-Assisted Clinical Decision Support Framework Using Ensemble ML
            for Chronic Disease Prediction
          </span>
          <span>
            B.Tech AI &amp; DS Research Prototype — For Academic Investigation
            Only
          </span>
        </div>
      </div>
    </footer>
  );
}

export default Footer;
