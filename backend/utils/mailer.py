"""
SMTP email helper for sending 6-digit verification OTPs and subscription
confirmation emails from the configured Gmail/SMTP account.
"""

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import smtplib
import ssl

from config import Config


def is_smtp_configured() -> bool:
    """Return True if SMTP credentials are configured."""
    return bool(Config.SMTP_HOST and Config.SMTP_USER and Config.SMTP_PASS)


def send_email(to_email: str, subject: str, html_body: str, text_body: str) -> tuple[bool, str]:
    """
    Send an email via SMTP STARTTLS.
    Returns (success, status_message).
    """
    if not is_smtp_configured():
        return False, "SMTP credentials are not configured in .env."

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"{Config.SMTP_FROM_NAME} <{Config.SMTP_USER}>"
    msg["To"] = to_email

    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    context = ssl.create_default_context()
    try:
        with smtplib.SMTP(Config.SMTP_HOST, Config.SMTP_PORT, timeout=12) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(Config.SMTP_USER, Config.SMTP_PASS)
            server.sendmail(Config.SMTP_USER, [to_email], msg.as_string())
        return True, "Email sent successfully."
    except smtplib.SMTPAuthenticationError:
        return (
            False,
            "SMTP authentication failed. Gmail may require a 16-character Google App Password for SMTP_PASS.",
        )
    except Exception as exc:
        return False, f"Failed to send email: {type(exc).__name__}"


def send_otp_email(to_email: str, otp_code: str, purpose: str) -> tuple[bool, str]:
    """Send a 6-digit verification code for signup or forgot-password."""
    if purpose == "reset":
        title = "Password Reset Verification Code"
        intro = "Use the 6-digit verification code below to reset your password."
    else:
        title = "Email Verification Code"
        intro = "Welcome to Clinical Decision Support! Enter the 6-digit code below to verify your email and complete sign up."

    subject = f"{title} — {otp_code}"
    text_body = (
        f"{title}\n\n"
        f"{intro}\n\n"
        f"Verification Code: {otp_code}\n"
        f"This code expires in 10 minutes.\n\n"
        f"If you did not request this, please ignore this email."
    )
    html_body = f"""
    <div style="font-family:Inter,Segoe UI,Arial,sans-serif;max-width:520px;margin:0 auto;padding:24px;background:#edf4f7;border-radius:16px;">
      <div style="background:#ffffff;border-radius:14px;padding:28px;border-top:4px solid #0b7a75;">
        <h2 style="margin:0 0 10px;color:#0b1f33;font-size:20px;">{title}</h2>
        <p style="margin:0 0 20px;color:#334e68;font-size:14px;line-height:1.6;">{intro}</p>
        <div style="background:#e6f0f5;border-radius:10px;padding:16px;text-align:center;margin-bottom:20px;">
          <span style="font-family:monospace;font-size:30px;font-weight:700;letter-spacing:8px;color:#0b7a75;">{otp_code}</span>
        </div>
        <p style="margin:0;color:#627d98;font-size:12px;">
          This code expires in <strong>10 minutes</strong>. Do not share it with anyone.
        </p>
      </div>
    </div>
    """
    return send_email(to_email, subject, html_body, text_body)


def send_subscribe_email(to_email: str) -> tuple[bool, str]:
    """Send a subscription confirmation email from chronicdiseaseprediction@gmail.com."""
    subject = "Subscribed to Clinical Decision Support Updates"
    text_body = (
        "Thank you for subscribing to the AI-Assisted Clinical Decision Support Framework!\n\n"
        "You will receive updates on our Heart Disease, Diabetes, and Chronic Kidney Disease (CKD) "
        "screening modules and research milestones.\n\n"
        "Note: This platform is an academic research prototype and not for clinical diagnosis."
    )
    html_body = """
    <div style="font-family:Inter,Segoe UI,Arial,sans-serif;max-width:520px;margin:0 auto;padding:24px;background:#edf4f7;border-radius:16px;">
      <div style="background:#ffffff;border-radius:14px;padding:28px;border-top:4px solid #0b7a75;">
        <h2 style="margin:0 0 10px;color:#0b1f33;font-size:20px;">Subscription Confirmed</h2>
        <p style="margin:0 0 14px;color:#334e68;font-size:14px;line-height:1.6;">
          Thank you for subscribing to updates from the <strong>AI-Assisted Clinical Decision Support Framework</strong>.
        </p>
        <p style="margin:0 0 18px;color:#334e68;font-size:14px;line-height:1.6;">
          You will receive notifications on Heart Disease, Diabetes, and Chronic Kidney Disease (CKD) module releases and explainable AI insights.
        </p>
        <p style="margin:0;color:#627d98;font-size:12px;">
          Academic research prototype only — not a substitute for professional medical diagnosis.
        </p>
      </div>
    </div>
    """
    return send_email(to_email, subject, html_body, text_body)
