import axios from "axios";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://localhost:5000";

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 10000,
});

/**
 * Check Flask backend health and MongoDB connection status.
 */
export async function fetchHealthStatus() {
  const response = await apiClient.get("/api/health");
  return response.data;
}

/**
 * Fetch prediction history from the backend.
 * @param {string} [disease] Optional disease key filter
 * @param {number} [limit] Optional max number of records (1-100)
 */
export async function fetchPredictionHistory(disease, limit) {
  const params = {};
  if (disease) {
    params.disease = disease;
  }
  if (limit) {
    params.limit = limit;
  }
  const response = await apiClient.get("/api/history", { params });
  return response.data;
}

/**
 * Submit feature inputs to a specific disease prediction endpoint.
 * Keeps each disease module independent by routing to its own API path.
 *
 * @param {"heart" | "diabetes" | "ckd"} moduleKey
 * @param {Record<string, string | number>} payload
 */
export async function submitDiseasePrediction(moduleKey, payload) {
  const endpointMap = {
    heart: "/api/heart/predict",
    diabetes: "/api/diabetes/predict",
    ckd: "/api/ckd/predict",
  };

  const endpoint = endpointMap[moduleKey];
  if (!endpoint) {
    throw new Error(`Unsupported disease module: ${moduleKey}`);
  }

  const response = await apiClient.post(endpoint, payload);
  return response.data;
}

export async function signupSendOtp(payload) {
  const response = await apiClient.post("/api/auth/signup/send-otp", payload);
  return response.data;
}

export async function signupVerifyOtp(payload) {
  const response = await apiClient.post("/api/auth/signup/verify-otp", payload);
  return response.data;
}

export async function signinWithEmail(payload) {
  const response = await apiClient.post("/api/auth/signin", payload);
  return response.data;
}

export async function continueWithGoogle(payload) {
  const response = await apiClient.post("/api/auth/google", payload);
  return response.data;
}

export async function forgotPasswordSendOtp(payload) {
  const response = await apiClient.post(
    "/api/auth/forgot-password/send-otp",
    payload
  );
  return response.data;
}

export async function forgotPasswordReset(payload) {
  const response = await apiClient.post(
    "/api/auth/forgot-password/reset",
    payload
  );
  return response.data;
}

export async function fetchCurrentUser(token) {
  const response = await apiClient.get("/api/auth/me", {
    headers: { Authorization: `Bearer ${token}` },
  });
  return response.data;
}

export async function subscribeUpdates(email) {
  const response = await apiClient.post("/api/subscribe", { email });
  return response.data;
}

export async function sendAssistantMessage(message, page = "/") {
  const response = await apiClient.post("/api/assistant/chat", {
    message,
    page,
  });
  return response.data;
}

export default apiClient;
