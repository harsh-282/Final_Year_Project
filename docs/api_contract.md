# API Contract

Base URL (Local Development): `http://localhost:5000`

All endpoints communicate using `application/json`.

---

## 1. System Health Check

- **Method & Path:** `GET /api/health`
- **Description:** Returns backend service status and non-blocking MongoDB Atlas connection diagnostics.

### Example Response (`200 OK`)

```json
{
  "success": true,
  "status": "ok",
  "service": "Clinical Decision Support Framework API",
  "modules": ["heart_disease", "diabetes", "ckd"],
  "database": {
    "configured": false,
    "connected": false,
    "database": "clinical_decision_support",
    "message": "MONGO_URI environment variable is not set."
  }
}
```

---

## 2. Common Prediction Response Contract

All three disease prediction endpoints **must** return the same top-level JSON structure:

```json
{
  "success": true,
  "disease": "<disease_key>",
  "prediction": null,
  "probability": null,
  "model_name": null,
  "explanation": null
}
```

> **Starter Phase Note:** Until verified ML models are trained and integrated, `prediction`, `probability`, `model_name`, and `explanation` return `null`.

### Error Response (`400 Bad Request` / `404` / `500`)

```json
{
  "success": false,
  "error": "Request body must be a valid JSON object."
}
```

---

## 3. Disease Prediction Endpoints

### 3.1 Heart Disease Prediction

- **Method & Path:** `POST /api/heart/predict`
- **Disease Identifier:** `"heart_disease"`
- **Request Body:** JSON object containing configurable Heart Disease input fields (final feature names and types will be locked after dataset verification).

**Placeholder Response (`200 OK`):**

```json
{
  "success": true,
  "disease": "heart_disease",
  "prediction": null,
  "probability": null,
  "model_name": null,
  "explanation": null
}
```

### 3.2 Diabetes Prediction

- **Method & Path:** `POST /api/diabetes/predict`
- **Disease Identifier:** `"diabetes"`
- **Request Body:** JSON object containing configurable Diabetes input fields.

**Placeholder Response (`200 OK`):**

```json
{
  "success": true,
  "disease": "diabetes",
  "prediction": null,
  "probability": null,
  "model_name": null,
  "explanation": null
}
```

### 3.3 Chronic Kidney Disease (CKD) Prediction

- **Method & Path:** `POST /api/ckd/predict`
- **Disease Identifier:** `"ckd"`
- **Request Body:** JSON object containing configurable CKD input fields.

**Placeholder Response (`200 OK`):**

```json
{
  "success": true,
  "disease": "ckd",
  "prediction": null,
  "probability": null,
  "model_name": null,
  "explanation": null
}
```

---

## 4. Prediction History

- **Method & Path:** `GET /api/history`
- **Query Parameters (Optional):**
  - `disease`: Filter by `heart_disease`, `diabetes`, or `ckd`
  - `limit`: Integer between `1` and `100` (default `20`)

### Example Response (`200 OK`)

```json
{
  "success": true,
  "database": {
    "configured": false,
    "connected": false,
    "database": "clinical_decision_support",
    "message": "MONGO_URI environment variable is not set."
  },
  "count": 0,
  "history": []
}
```
