import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { sendAssistantMessage } from "../services/api";

const QUICK_PROMPTS = [
  "Explain Diabetes PIMA features & SHAP",
  "How does Heart Disease model work?",
  "What are the 24 CKD predictors?",
  "Summarize my latest prediction",
];

function formatMessageLine(line, idx) {
  const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <span key={idx}>
      {parts.map((part, pIdx) => {
        if (part.startsWith("**") && part.endsWith("**")) {
          return <strong key={pIdx}>{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith("`") && part.endsWith("`")) {
          return <code key={pIdx}>{part.slice(1, -1)}</code>;
        }
        return part;
      })}
      <br />
    </span>
  );
}

function AiAssistant() {
  const { pathname } = useLocation();
  const [isOpen, setIsOpen] = useState(false);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text:
        "Hello! I am **Clara AI**, your Clinical Decision Support assistant.\n" +
        "Ask me about **Heart Disease**, **Diabetes**, **CKD**, **SHAP/LIME**, or your **Prediction History**.",
    },
  ]);

  const endRef = useRef(null);

  useEffect(() => {
    if (isOpen && endRef.current) {
      endRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, isOpen]);

  const submitPrompt = async (promptText) => {
    const trimmed = promptText.trim();
    if (!trimmed || loading) return;

    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setInput("");
    setLoading(true);

    try {
      const data = await sendAssistantMessage(trimmed, pathname);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.reply || "No response generated.",
        },
      ]);
    } catch (err) {
      const errMsg =
        err.response?.data?.error ||
        "Unable to reach Clara AI backend on http://localhost:5000.";
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `**Connection Notice:** ${errMsg}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleFormSubmit = (e) => {
    e.preventDefault();
    submitPrompt(input);
  };

  return (
    <div className="ai-widget-root">
      {isOpen && (
        <section
          className="surface-card ai-chat-panel"
          aria-label="Clara AI Clinical Assistant"
        >
          <header className="ai-chat-header">
            <div className="ai-chat-brand">
              <span className="ai-pulse-dot" aria-hidden="true" />
              <div>
                <div className="ai-chat-title">Clara AI</div>
                <div className="ai-chat-sub">Clinical ML &amp; XAI Assistant</div>
              </div>
            </div>
            <button
              type="button"
              className="ai-chat-close"
              onClick={() => setIsOpen(false)}
              aria-label="Close AI Assistant"
            >
              ×
            </button>
          </header>

          <div className="ai-chat-body">
            {messages.map((msg, index) => (
              <div
                key={index}
                className={`ai-msg ${msg.role === "user" ? "is-user" : "is-bot"}`}
              >
                <div className="ai-msg-bubble">
                  {msg.text.split("\n").map((line, lIdx) => formatMessageLine(line, lIdx))}
                </div>
              </div>
            ))}
            {loading && (
              <div className="ai-msg is-bot">
                <div className="ai-msg-bubble ai-typing">
                  <span className="spinner spinner-dark" aria-hidden="true" />
                  <span>Analyzing clinical context...</span>
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          <div className="ai-quick-prompts">
            {QUICK_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                className="ai-quick-chip"
                onClick={() => submitPrompt(prompt)}
                disabled={loading}
              >
                {prompt}
              </button>
            ))}
          </div>

          <form onSubmit={handleFormSubmit} className="ai-chat-input-row">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask Clara AI about Diabetes, Heart, CKD..."
              aria-label="Ask Clara AI"
              disabled={loading}
            />
            <button
              type="submit"
              className="btn btn-primary ai-send-btn"
              disabled={loading || !input.trim()}
            >
              Send
            </button>
          </form>
        </section>
      )}

      <button
        type="button"
        className={`ai-fab ${isOpen ? "is-open" : ""}`}
        onClick={() => setIsOpen((prev) => !prev)}
        aria-expanded={isOpen}
        aria-label="Toggle Clara AI Assistant"
      >
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M12 2a4 4 0 0 1 4 4v2h2a2 2 0 0 1 2 2v8a4 4 0 0 1-4 4H8a4 4 0 0 1-4-4v-8a2 2 0 0 1 2-2h2V6a4 4 0 0 1 4-4z" />
          <circle cx="9" cy="13" r="1" />
          <circle cx="15" cy="13" r="1" />
        </svg>
        <span>CLARA AI</span>
      </button>
    </div>
  );
}

export default AiAssistant;
