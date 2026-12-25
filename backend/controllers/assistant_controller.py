"""
Controller for the Clinical AI Assistant (`POST /api/assistant/chat`).

Provides grounded answers on Diabetes, Heart Disease, CKD features,
ensemble ML models, SHAP/LIME explainability, and platform navigation.
Uses Gemini API if `GEMINI_API_KEY` is configured, and seamlessly falls back
to a deterministic domain-grounded clinical ML knowledge engine when offline.
"""

import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from flask import jsonify

from config import Config
from database.mongodb import get_prediction_history
from utils.response import build_error_response

SYSTEM_CONTEXT = (
    "You are Clara AI, the built-in academic research assistant for the "
    "'AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic "
    "Disease Prediction' (Heart Disease, Diabetes, CKD). Be concise, accurate, and "
    "always note that predictions are for academic research only, not medical diagnosis."
)

KNOWLEDGE_BASE = [
    {
        "keywords": ["diabetes", "pima", "glucose", "bmi", "insulin", "pedigree", "pregnancies", "skinthickness"],
        "reply": (
            "**Diabetes Module (PIMA Indians Dataset — 8 Features):**\n"
            "• **Model:** Random Forest (5-fold CV ROC-AUC: `0.8154`, Test ROC-AUC: `0.8181`, Test F1: `0.6535`).\n"
            "• **Top SHAP Drivers:** `Glucose` (mg/dL), `BMI` (kg/m²), `Age` (Years), and `DiabetesPedigreeFunction`.\n"
            "• **Zero-Value Handling:** `0` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` is treated as unrecorded and imputed via training-set medians (`Pregnancies=0` is kept as valid).\n"
            "• **Try it:** Open **Diabetes** in the top menu and click **Load Sample Case** → **Predict Diabetes**."
        ),
    },
    {
        "keywords": ["heart", "cardio", "cleveland", "cp", "trestbps", "chol", "thalach", "oldpeak", "thal", "angina", "exang"],
        "reply": (
            "**Heart Disease Module (Cleveland Dataset — 13 Features):**\n"
            "• **Model:** Regularized Logistic Regression (`C=0.1`, Test ROC-AUC: `0.9610`, Test Recall: `0.9286`, Test F1: `0.8667`).\n"
            "• **Key Predictors:** `cp` (Chest Pain Type 1–4), `thal` (3/6/7), `ca` (0–3 colored vessels), `oldpeak` (ST depression), `exang` (exercise-induced angina), and `thalach` (max heart rate).\n"
            "• **Try it:** Open **Heart Disease** in the navbar and click **Load Sample Case** → **Predict Heart Disease**."
        ),
    },
    {
        "keywords": ["ckd", "kidney", "renal", "creatinine", "urea", "albumin", "hemoglobin", "hemo", "sg", "bgr"],
        "reply": (
            "**Chronic Kidney Disease (CKD) Module (24 Clinical Predictors):**\n"
            "• **Model:** Tuned Soft Voting Ensemble (Logistic Regression + Random Forest + SVM + XGBoost; Test ROC-AUC: `1.000`, Test F1: `1.000`).\n"
            "• **Key Clinical Drivers:** Serum creatinine (`sc`), blood urea (`bu`), hemoglobin (`hemo`), packed cell volume (`pcv`), urine specific gravity (`sg`), and albumin (`al`).\n"
            "• **Try it:** Open **CKD** in the navbar and click **Load Sample Case** → **Predict CKD**."
        ),
    },
    {
        "keywords": ["shap", "lime", "xai", "explain", "contribution", "feature", "impact"],
        "reply": (
            "**Explainable AI (SHAP & LIME):**\n"
            "• **SHAP** quantifies each feature's exact local contribution pushing the predicted probability **up** (positive / red badge) or **down** (negative / teal badge) relative to the baseline.\n"
            "• **LIME** fits an interpretable local surrogate around the patient's input.\n"
            "• Every prediction card displays the top contributing features and raw API response for auditability."
        ),
    },
    {
        "keywords": ["history", "mongodb", "database", "save", "record", "audit"],
        "reply": (
            "**Prediction History & MongoDB Atlas:**\n"
            "• Every prediction from **Heart Disease**, **Diabetes**, and **CKD** is logged non-blockingly to MongoDB Atlas (`predictions` collection).\n"
            "• Open the **History** tab to filter by disease (`All`, `Diabetes`, `Heart Disease`, `CKD`) and inspect timestamps, probabilities, and input features."
        ),
    },
    {
        "keywords": ["signin", "sign in", "signup", "sign up", "otp", "google", "password", "subscribe", "email"],
        "reply": (
            "**Account & Email Features:**\n"
            "• Click **Sign In** in the navbar to use **Continue with Google** or **Continue with Email**.\n"
            "• **Sign Up** and **Forgot Password** send a **6-digit verification code** (valid 10 minutes) via `chronicdiseaseprediction@gmail.com`.\n"
            "• You can also subscribe to research updates in the footer."
        ),
    },
]


def _query_gemini(prompt: str, context_summary: str) -> str | None:
    """Call Gemini REST API if GEMINI_API_KEY is configured."""
    if not Config.GEMINI_API_KEY:
        return None

    full_prompt = (
        f"{SYSTEM_CONTEXT}\n\n"
        f"Platform Context:\n{context_summary}\n\n"
        f"User Question: {prompt}"
    )
    body = json.dumps(
        {"contents": [{"parts": [{"text": full_prompt}]}]}
    ).encode("utf-8")

    for model in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        req = Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": Config.GEMINI_API_KEY,
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts and "text" in parts[0]:
                    return parts[0]["text"].strip()
        except (URLError, ValueError, KeyError, IndexError):
            continue
    return None


def _build_local_reply(message: str, page_context: str, latest_history: list[dict]) -> str:
    """Deterministic clinical ML assistant reply when no external LLM key is set."""
    q = message.lower()

    if any(w in q for w in ["latest", "recent", "last prediction", "my result", "history result"]):
        if latest_history:
            rec = latest_history[0]
            disease = rec.get("disease", "unknown").replace("_", " ").title()
            pred = rec.get("prediction")
            model = rec.get("model_name") or "Ensemble ML"
            prob = rec.get("probability")
            return (
                f"**Latest Recorded Prediction ({disease}):**\n"
                f"• **Outcome Class:** `{pred}` ({'Positive Risk' if pred == 1 else 'Low/Negative Risk'})\n"
                f"• **Probability:** `{json.dumps(prob)}`\n"
                f"• **Model:** {model}\n"
                f"• You can inspect full input features on the **History** page.\n\n"
                "_Academic research prototype only — not a medical diagnosis._"
            )
        return (
            "No recent predictions are stored in MongoDB History yet. "
            "Run a screening on **Diabetes**, **Heart Disease**, or **CKD**, then ask me again!"
        )

    best_entry = None
    best_score = 0
    for entry in KNOWLEDGE_BASE:
        score = sum(1 for kw in entry["keywords"] if kw in q)
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry and best_score > 0:
        return (
            f"{best_entry['reply']}\n\n"
            "_Note: Academic research prototype only — not a substitute for clinical diagnosis._"
        )

    page_hint = f" (currently viewing `{page_context}`)" if page_context else ""
    return (
        f"Hello! I am **Clara AI**{page_hint}. I can help you with:\n"
        "• **Diabetes (PIMA 8 features)** — Glucose, BMI, Age, zero-imputation & SHAP drivers\n"
        "• **Heart Disease (Cleveland 13 features)** — Chest pain, ST depression, vessels & Logistic Regression\n"
        "• **CKD (24 clinical features)** — Serum creatinine, urea, hemoglobin & Soft Voting Ensemble\n"
        "• **XAI & History** — How SHAP/LIME works, or summarizing your latest MongoDB prediction\n\n"
        "Ask me any question about the models, clinical features, or how to run a screening!"
    )


def chat_with_assistant(payload):
    """Handle `POST /api/assistant/chat` requests."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    message = str(payload.get("message", "")).strip()
    page_context = str(payload.get("page", "")).strip()

    if not message:
        return build_error_response("Message cannot be empty.", 400)
    if len(message) > 1500:
        return build_error_response("Message must be 1500 characters or fewer.", 400)

    latest_history = get_prediction_history(limit=3)
    history_text = (
        json.dumps(latest_history[0], default=str) if latest_history else "None"
    )
    context_summary = (
        f"Current page: {page_context or '/'}. "
        f"Modules: Diabetes (Random Forest + SHAP, 8 PIMA features), "
        f"Heart Disease (Logistic Regression, 13 Cleveland features), "
        f"CKD (Soft Voting Ensemble, 24 features). "
        f"Latest MongoDB prediction: {history_text}"
    )

    llm_reply = _query_gemini(message, context_summary)
    if llm_reply:
        reply = llm_reply
        source = "gemini"
    else:
        reply = _build_local_reply(message, page_context, latest_history)
        source = "clinical_knowledge_engine"

    return (
        jsonify(
            {
                "success": True,
                "reply": reply,
                "source": source,
            }
        ),
        200,
    )
