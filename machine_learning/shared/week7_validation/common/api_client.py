"""
Lightweight HTTP client for Week 7 API validation using Python stdlib.
Supports health checks, JSON POST requests, and raw/malformed payload testing.
"""

import json
import urllib.error
import urllib.request
from typing import Any


def check_health(
    base_url: str, health_endpoint: str = "/api/health", timeout: int = 5
) -> dict[str, Any]:
    """Check whether the Flask API health endpoint is reachable."""
    url = base_url.rstrip("/") + "/" + health_endpoint.lstrip("/")
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw_text)
            except json.JSONDecodeError:
                body = raw_text
            return {
                "reachable": True,
                "status_code": resp.status,
                "body": body,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        raw_text = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw_text)
        except json.JSONDecodeError:
            body = raw_text
        return {
            "reachable": True,
            "status_code": exc.code,
            "body": body,
            "error": str(exc),
        }
    except Exception as exc:
        return {
            "reachable": False,
            "status_code": None,
            "body": None,
            "error": str(exc),
        }


def post_raw(
    base_url: str,
    endpoint: str,
    raw_bytes: bytes,
    content_type: str = "application/json",
    timeout: int = 10,
) -> dict[str, Any]:
    """Send raw bytes to an endpoint (useful for malformed JSON or invalid content types)."""
    url = base_url.rstrip("/") + "/" + endpoint.lstrip("/")
    headers = {}
    if content_type is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=raw_bytes, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw_text)
            except json.JSONDecodeError:
                body = raw_text
            return {
                "reachable": True,
                "status_code": resp.status,
                "body": body,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        raw_text = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw_text)
        except json.JSONDecodeError:
            body = raw_text
        return {
            "reachable": True,
            "status_code": exc.code,
            "body": body,
            "error": None,
        }
    except Exception as exc:
        return {
            "reachable": False,
            "status_code": None,
            "body": None,
            "error": str(exc),
        }


def post_json(
    base_url: str, endpoint: str, payload: Any, timeout: int = 10
) -> dict[str, Any]:
    """Serialize payload as JSON and send a POST request."""
    raw_bytes = json.dumps(payload).encode("utf-8")
    return post_raw(
        base_url=base_url,
        endpoint=endpoint,
        raw_bytes=raw_bytes,
        content_type="application/json",
        timeout=timeout,
    )
