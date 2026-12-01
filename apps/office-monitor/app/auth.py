"""Cookie-based HMAC authentication helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from fastapi import Cookie, HTTPException, Request, Response, status

from .config import get_settings

COOKIE_NAME = "office_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600


def _sign(payload_b64: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()


def create_session_token(username: str, secret: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Create an HMAC-SHA256 signed session token."""
    payload = {"u": username, "exp": int(time.time()) + ttl_seconds}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = _sign(b64, secret)
    return f"{b64}.{sig}"


def verify_session_token(token: str | None, secret: str) -> str | None:
    """Verify session token signature and expiration. Returns username if valid."""
    if not token or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected = _sign(b64, secret)
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        username = payload.get("u")
        return str(username) if username else None
    except Exception:
        return None


def verify_credentials(username: str, password: str) -> bool:
    """Constant-time check against configured APP_USERNAME and APP_PASSWORD."""
    settings = get_settings()
    user_ok = hmac.compare_digest(username.strip(), settings.app_username)
    pass_ok = hmac.compare_digest(password, settings.app_password)
    return user_ok and pass_ok


def set_session_cookie(request: Request, response: Response, username: str) -> None:
    """Attach signed HTTPOnly session cookie to response."""
    settings = get_settings()
    secret = settings.resolve_session_secret()
    token = create_session_token(username, secret)
    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
    is_https = request.url.scheme == "https" or forwarded_proto == "https"
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    """Delete the session cookie."""
    response.delete_cookie(key=COOKIE_NAME, path="/")


def get_current_user(office_session: str | None = Cookie(default=None, alias=COOKIE_NAME)) -> str | None:
    """Return current authenticated username or None."""
    secret = get_settings().resolve_session_secret()
    return verify_session_token(office_session, secret)


def require_auth(office_session: str | None = Cookie(default=None, alias=COOKIE_NAME)) -> str:
    """FastAPI dependency enforcing authenticated session."""
    user = get_current_user(office_session)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或登录已过期",
        )
    return user
