import { useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";
import {
  continueWithGoogle,
  forgotPasswordReset,
  forgotPasswordSendOtp,
  signinWithEmail,
  signupSendOtp,
  signupVerifyOtp,
} from "../services/api";

function EyeIcon({ open }) {
  return open ? (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
      <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
      <line x1="1" y1="1" x2="23" y2="23" />
    </svg>
  ) : (
    <svg
      width="17"
      height="17"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

function evaluatePassword(pw) {
  const rules = {
    length: pw.length >= 8,
    uppercase: /[A-Z]/.test(pw),
    number: /\d/.test(pw),
    special: /[!@#$%^&*(),.?":{}|<>_\-+=]/.test(pw),
  };
  const passedCount = Object.values(rules).filter(Boolean).length;
  let label = "Weak";
  let level = "weak";
  if (passedCount === 4) {
    label = "Strong";
    level = "strong";
  } else if (passedCount >= 2) {
    label = "Fair";
    level = "fair";
  }
  return { rules, passedCount, label, level };
}

function getErrorMessage(err, fallback) {
  if (err.response?.data?.error) return err.response.data.error;
  if (err.code === "ERR_NETWORK" || !err.response) {
    return "Unable to reach Flask backend on http://localhost:5000.";
  }
  return fallback;
}

function AuthModal() {
  const { isAuthModalOpen, authModalMode, closeAuthModal, login } = useAuth();

  // "options" | "signup" | "signup-otp" | "signin" | "forgot" | "forgot-otp" | "google"
  const [view, setView] = useState("options");

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [otp, setOtp] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmNewPassword, setConfirmNewPassword] = useState("");

  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);
  const [showNewPassword, setShowNewPassword] = useState(false);

  const [googleEmail, setGoogleEmail] = useState("");
  const [googleName, setGoogleName] = useState("");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [successMsg, setSuccessMsg] = useState("");

  useEffect(() => {
    if (!isAuthModalOpen) return;
    setView(authModalMode || "options");
    setError("");
    setSuccessMsg("");
    setOtp("");
    setShowPassword(false);
    setShowConfirmPassword(false);
    setShowNewPassword(false);
  }, [isAuthModalOpen, authModalMode]);

  useEffect(() => {
    if (!isAuthModalOpen) return;
    const onKeyDown = (e) => {
      if (e.key === "Escape") closeAuthModal();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isAuthModalOpen, closeAuthModal]);

  if (!isAuthModalOpen) return null;

  const pwEval = evaluatePassword(password);
  const resetPwEval = evaluatePassword(newPassword);

  const goTo = (nextView) => {
    setView(nextView);
    setError("");
    setSuccessMsg("");
    setOtp("");
  };

  const handleSignUpSendOtp = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessMsg("");

    if (pwEval.passedCount < 4) {
      setError(
        "Password must meet all 4 requirements (8+ chars, 1 uppercase, 1 number, 1 special character)."
      );
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setLoading(true);
    try {
      const data = await signupSendOtp({ name, email, password });
      setSuccessMsg(data.message);
      setView("signup-otp");
    } catch (err) {
      setError(getErrorMessage(err, "Failed to send 6-digit verification code."));
    } finally {
      setLoading(false);
    }
  };

  const handleSignUpVerifyOtp = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const data = await signupVerifyOtp({ email, otp });
      login(data.token, data.user);
    } catch (err) {
      setError(getErrorMessage(err, "Verification failed."));
    } finally {
      setLoading(false);
    }
  };

  const handleSignIn = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessMsg("");
    setLoading(true);
    try {
      const data = await signinWithEmail({ email, password });
      login(data.token, data.user);
    } catch (err) {
      setError(getErrorMessage(err, "Sign in failed."));
    } finally {
      setLoading(false);
    }
  };

  const handleForgotSendOtp = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessMsg("");
    setLoading(true);
    try {
      const data = await forgotPasswordSendOtp({ email });
      setSuccessMsg(data.message);
      setView("forgot-otp");
    } catch (err) {
      setError(getErrorMessage(err, "Failed to send verification OTP."));
    } finally {
      setLoading(false);
    }
  };

  const handleForgotReset = async (e) => {
    e.preventDefault();
    setError("");
    if (resetPwEval.passedCount < 4) {
      setError(
        "New password must meet all 4 requirements (8+ chars, 1 uppercase, 1 number, 1 special character)."
      );
      return;
    }
    if (newPassword !== confirmNewPassword) {
      setError("New passwords do not match.");
      return;
    }

    setLoading(true);
    try {
      const data = await forgotPasswordReset({
        email,
        otp,
        new_password: newPassword,
      });
      setSuccessMsg(data.message);
      setPassword("");
      setNewPassword("");
      setConfirmNewPassword("");
      setOtp("");
      setView("signin");
    } catch (err) {
      setError(getErrorMessage(err, "Password reset failed."));
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const data = await continueWithGoogle({
        email: googleEmail,
        name: googleName,
      });
      login(data.token, data.user);
    } catch (err) {
      setError(getErrorMessage(err, "Google sign-in failed."));
    } finally {
      setLoading(false);
    }
  };

  const headerTitle =
    view === "signup" || view === "signup-otp"
      ? "CREATE ACCOUNT"
      : view === "forgot" || view === "forgot-otp"
        ? "RESET PASSWORD"
        : view === "google"
          ? "CONTINUE WITH GOOGLE"
          : "SIGN IN";

  const headerSubtitle =
    view === "forgot"
      ? "Enter your registered email address to receive a 6-digit verification code."
      : view === "forgot-otp"
        ? `Enter the 6-digit code sent to ${email} and choose a new password.`
        : view === "signup-otp"
          ? `Enter the 6-digit verification code sent to ${email}.`
          : "Sign in to access chronic disease screening and saved prediction history.";

  return (
    <div
      className="auth-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) closeAuthModal();
      }}
    >
      <div className="surface-card auth-modal-card">
        <button
          type="button"
          className="auth-modal-close"
          onClick={closeAuthModal}
          aria-label="Close sign in dialog"
        >
          ×
        </button>

        <div className="auth-modal-brand">
          <span className="brand-mark auth-modal-logo" aria-hidden="true">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
            </svg>
          </span>
          <span>CLINICAL DECISION SUPPORT</span>
        </div>

        <h2 id="auth-modal-title" className="auth-modal-title">
          {headerTitle}
        </h2>
        <p className="auth-modal-subtitle">{headerSubtitle}</p>

        {error && (
          <div className="api-error-banner" role="alert" style={{ marginBottom: "14px" }}>
            <div className="api-error-content">
              <div className="api-error-message">{error}</div>
            </div>
            <button
              type="button"
              className="btn-error-dismiss"
              onClick={() => setError("")}
            >
              Dismiss
            </button>
          </div>
        )}

        {successMsg && (
          <div
            className="db-status-banner is-connected"
            role="status"
            style={{ marginBottom: "14px" }}
          >
            <span>{successMsg}</span>
          </div>
        )}

        {/* 1. Initial Options View (same as reference video) */}
        {view === "options" && (
          <div className="auth-options-stack">
            <button
              type="button"
              className="btn-google"
              onClick={() => goTo("google")}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
                <path
                  fill="#EA4335"
                  d="M12 5c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 1.09 14.97 0 12 0 7.31 0 3.26 2.69 1.29 6.61l3.66 2.84C5.82 6.86 8.66 5 12 5z"
                />
                <path
                  fill="#4285F4"
                  d="M23.49 12.27c0-.79-.07-1.54-.19-2.27H12v4.51h6.44c-.28 1.48-1.12 2.74-2.38 3.58l3.73 2.9c2.18-2.01 3.7-4.97 3.7-8.72z"
                />
                <path
                  fill="#FBBC05"
                  d="M4.95 14.55c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09L1.29 7.53C.47 9.16 0 10.99 0 12.46s.47 3.3 1.29 4.93l3.66-2.84z"
                />
                <path
                  fill="#34A853"
                  d="M12 24c3.24 0 5.95-1.07 7.94-2.91l-3.73-2.9c-1.07.72-2.45 1.15-4.21 1.15-3.34 0-6.18-2.25-7.19-5.29l-3.66 2.84C3.26 21.31 7.31 24 12 24z"
                />
              </svg>
              Continue with Google
            </button>

            <div className="auth-divider">
              <span>OR</span>
            </div>

            <button
              type="button"
              className="btn-email-option"
              onClick={() => goTo("signup")}
            >
              <svg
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
                <rect x="2" y="4" width="20" height="16" rx="2" />
                <path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7" />
              </svg>
              Continue with Email
            </button>

            <div className="auth-footer-links">
              <span>
                Already have an account?{" "}
                <button
                  type="button"
                  className="auth-text-link"
                  onClick={() => goTo("signin")}
                >
                  Log In
                </button>
              </span>
            </div>
          </div>
        )}

        {/* 2. Continue with Google View */}
        {view === "google" && (
          <form onSubmit={handleGoogleSubmit} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-google-email">GOOGLE EMAIL</label>
              <input
                id="modal-google-email"
                type="email"
                value={googleEmail}
                onChange={(e) => setGoogleEmail(e.target.value)}
                placeholder="name@gmail.com"
                required
                disabled={loading}
              />
            </div>
            <div className="form-field">
              <label htmlFor="modal-google-name">FULL NAME</label>
              <input
                id="modal-google-name"
                type="text"
                value={googleName}
                onChange={(e) => setGoogleName(e.target.value)}
                placeholder="Enter your full name"
                required
                disabled={loading}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Signing In..." : "Continue with Google"}
            </button>
            <div className="auth-footer-links">
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("options")}
              >
                ← Back to options
              </button>
            </div>
          </form>
        )}

        {/* 3. Create Account (Continue with Email) */}
        {view === "signup" && (
          <form onSubmit={handleSignUpSendOtp} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-signup-name">FULL NAME</label>
              <input
                id="modal-signup-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Enter your full name"
                required
                disabled={loading}
              />
            </div>

            <div className="form-field">
              <label htmlFor="modal-signup-email">EMAIL ADDRESS</label>
              <input
                id="modal-signup-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
                required
                disabled={loading}
              />
            </div>

            <div className="form-field">
              <label htmlFor="modal-signup-password">PASSWORD</label>
              <div className="input-with-eye">
                <input
                  id="modal-signup-password"
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  required
                  disabled={loading}
                />
                <button
                  type="button"
                  className="btn-eye-toggle"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  <EyeIcon open={showPassword} />
                </button>
              </div>

              <div className="pw-strength-row">
                <div className="pw-strength-track">
                  <div
                    className={`pw-strength-fill is-${pwEval.level}`}
                    style={{ width: `${(pwEval.passedCount / 4) * 100}%` }}
                  />
                </div>
                <span className={`pw-strength-label is-${pwEval.level}`}>
                  {pwEval.label}
                </span>
              </div>

              <div className="pw-rules-grid">
                <span className={`pw-rule ${pwEval.rules.length ? "is-met" : ""}`}>
                  ● 8+ chars
                </span>
                <span className={`pw-rule ${pwEval.rules.uppercase ? "is-met" : ""}`}>
                  ● 1 Uppercase
                </span>
                <span className={`pw-rule ${pwEval.rules.number ? "is-met" : ""}`}>
                  ● 1 Number
                </span>
                <span className={`pw-rule ${pwEval.rules.special ? "is-met" : ""}`}>
                  ● 1 Special (!@#$)
                </span>
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="modal-signup-confirm">CONFIRM PASSWORD</label>
              <div className="input-with-eye">
                <input
                  id="modal-signup-confirm"
                  type={showConfirmPassword ? "text" : "password"}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Re-enter your password"
                  required
                  disabled={loading}
                />
                <button
                  type="button"
                  className="btn-eye-toggle"
                  onClick={() => setShowConfirmPassword((prev) => !prev)}
                  aria-label={
                    showConfirmPassword ? "Hide confirm password" : "Show confirm password"
                  }
                >
                  <EyeIcon open={showConfirmPassword} />
                </button>
              </div>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Sending 6-Digit Code..." : "Create Account & Continue"}
            </button>

            <div className="auth-footer-links">
              <span>
                Already have an account?{" "}
                <button
                  type="button"
                  className="auth-text-link"
                  onClick={() => goTo("signin")}
                >
                  Log In
                </button>
              </span>
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("options")}
              >
                ← Back to options
              </button>
            </div>
          </form>
        )}

        {/* 4. Sign Up 6-Digit OTP Verification */}
        {view === "signup-otp" && (
          <form onSubmit={handleSignUpVerifyOtp} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-signup-otp">6-DIGIT VERIFICATION CODE</label>
              <input
                id="modal-signup-otp"
                type="text"
                inputMode="numeric"
                maxLength={6}
                pattern="\d{6}"
                className="otp-input"
                value={otp}
                onChange={(e) => setOtp(e.target.value.replace(/\D/g, ""))}
                placeholder="000000"
                required
                disabled={loading}
              />
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Verifying..." : "Verify & Create Account"}
            </button>

            <div className="auth-row-between">
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("signup")}
              >
                ← Edit details
              </button>
              <button
                type="button"
                className="auth-text-link"
                onClick={handleSignUpSendOtp}
                disabled={loading}
              >
                Resend 6-digit code
              </button>
            </div>
          </form>
        )}

        {/* 5. Sign In View */}
        {view === "signin" && (
          <form onSubmit={handleSignIn} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-signin-email">EMAIL ADDRESS</label>
              <input
                id="modal-signin-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
                required
                disabled={loading}
              />
            </div>

            <div className="form-field">
              <label htmlFor="modal-signin-password">PASSWORD</label>
              <div className="input-with-eye">
                <input
                  id="modal-signin-password"
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  required
                  disabled={loading}
                />
                <button
                  type="button"
                  className="btn-eye-toggle"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  <EyeIcon open={showPassword} />
                </button>
              </div>
            </div>

            <div className="auth-row-right">
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("forgot")}
              >
                Forgot password?
              </button>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Signing In..." : "Sign In & Continue"}
            </button>

            <div className="auth-footer-links">
              <span>
                Don&apos;t have an account?{" "}
                <button
                  type="button"
                  className="auth-text-link"
                  onClick={() => goTo("signup")}
                >
                  Sign up
                </button>
              </span>
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("options")}
              >
                ← Back to options
              </button>
            </div>
          </form>
        )}

        {/* 6. Reset Password — Send 6-Digit OTP */}
        {view === "forgot" && (
          <form onSubmit={handleForgotSendOtp} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-forgot-email">EMAIL ADDRESS</label>
              <input
                id="modal-forgot-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@example.com"
                required
                disabled={loading}
              />
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Sending Verification OTP..." : "Send Verification OTP"}
            </button>

            <div className="auth-footer-links">
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("signin")}
              >
                ← Back to Sign In
              </button>
            </div>
          </form>
        )}

        {/* 7. Reset Password — Verify 6-Digit OTP & Set New Password */}
        {view === "forgot-otp" && (
          <form onSubmit={handleForgotReset} className="auth-form">
            <div className="form-field">
              <label htmlFor="modal-forgot-otp">6-DIGIT VERIFICATION CODE</label>
              <input
                id="modal-forgot-otp"
                type="text"
                inputMode="numeric"
                maxLength={6}
                pattern="\d{6}"
                className="otp-input"
                value={otp}
                onChange={(e) => setOtp(e.target.value.replace(/\D/g, ""))}
                placeholder="000000"
                required
                disabled={loading}
              />
            </div>

            <div className="form-field">
              <label htmlFor="modal-forgot-new-pw">NEW PASSWORD</label>
              <div className="input-with-eye">
                <input
                  id="modal-forgot-new-pw"
                  type={showNewPassword ? "text" : "password"}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="Enter new password"
                  required
                  disabled={loading}
                />
                <button
                  type="button"
                  className="btn-eye-toggle"
                  onClick={() => setShowNewPassword((prev) => !prev)}
                  aria-label={showNewPassword ? "Hide password" : "Show password"}
                >
                  <EyeIcon open={showNewPassword} />
                </button>
              </div>
              <div className="pw-rules-grid">
                <span className={`pw-rule ${resetPwEval.rules.length ? "is-met" : ""}`}>
                  ● 8+ chars
                </span>
                <span className={`pw-rule ${resetPwEval.rules.uppercase ? "is-met" : ""}`}>
                  ● 1 Uppercase
                </span>
                <span className={`pw-rule ${resetPwEval.rules.number ? "is-met" : ""}`}>
                  ● 1 Number
                </span>
                <span className={`pw-rule ${resetPwEval.rules.special ? "is-met" : ""}`}>
                  ● 1 Special (!@#$)
                </span>
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="modal-forgot-confirm-pw">CONFIRM NEW PASSWORD</label>
              <input
                id="modal-forgot-confirm-pw"
                type="password"
                value={confirmNewPassword}
                onChange={(e) => setConfirmNewPassword(e.target.value)}
                placeholder="Re-enter new password"
                required
                disabled={loading}
              />
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
              disabled={loading}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              {loading ? "Updating Password..." : "Verify Code & Reset Password"}
            </button>

            <div className="auth-row-between">
              <button
                type="button"
                className="auth-text-link"
                onClick={() => goTo("forgot")}
              >
                ← Change email
              </button>
              <button
                type="button"
                className="auth-text-link"
                onClick={handleForgotSendOtp}
                disabled={loading}
              >
                Resend 6-digit code
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}

export default AuthModal;
