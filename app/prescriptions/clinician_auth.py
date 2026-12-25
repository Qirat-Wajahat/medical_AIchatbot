"""Clinician authentication for the prescription workflow.

Accounts are created only by an operator with ``app/tools/manage_clinicians.py``; there
is no self-registration. A clinician may approve protocols or authorize
prescriptions only when:
  * the account is active,
  * an administrator has recorded checking the registration with the council
    (the application cannot check a council register by itself; it records who
    checked it and when),
  * the clinician logged in recently, and
  * for each approval, the clinician re-enters their password (step-up check).

Passwords are stored only as salted hashes (werkzeug.security, scrypt).
"""

from __future__ import annotations

import hmac
import secrets
import time
from datetime import datetime, timedelta, timezone

from werkzeug.security import check_password_hash, generate_password_hash

from app.prescriptions import rx_store

SESSION_MAX_AGE_SECONDS = 30 * 60
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15
MIN_PASSWORD_LENGTH = 12
DEFAULT_SECRET_KEYS = {"dev-secret-key-change-me", "", None}


def hash_password(password: str) -> str:
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    return generate_password_hash(password)


def register_clinician(username: str, password: str, full_name: str, council: str, registration_number: str) -> int:
    for label, value in (("username", username), ("full name", full_name), ("council", council),
                         ("registration number", registration_number)):
        if not (value or "").strip():
            raise ValueError(f"{label} is required")
    return rx_store.create_clinician(username.strip().lower(), hash_password(password), full_name.strip(),
                                     council.strip(), registration_number.strip())


def can_authorize(account: dict | None) -> bool:
    return bool(account and account.get("active") and account.get("registration_verified_by"))


def _locked(account: dict) -> bool:
    until = account.get("locked_until")
    if not until:
        return False
    return datetime.fromisoformat(until) > datetime.now(timezone.utc)


def login(username: str, password: str) -> tuple[dict | None, str | None]:
    """Returns (account, None) on success or (None, error_code)."""
    account = rx_store.clinician_by_username((username or "").strip().lower())
    if account is None:
        # Same work and message as a wrong password, so usernames cannot be probed.
        check_password_hash(generate_password_hash("timing-equaliser"), password or "")
        return None, "invalid"
    if not account["active"]:
        return None, "inactive"
    if _locked(account):
        return None, "locked"
    if not check_password_hash(account["password_hash"], password or ""):
        locked_until = None
        if account["failed_logins"] + 1 >= MAX_FAILED_LOGINS:
            locked_until = (datetime.now(timezone.utc) + timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
        rx_store.record_login_result(account["id"], False, locked_until)
        return None, "invalid"
    rx_store.record_login_result(account["id"], True)
    return rx_store.clinician(account["id"]), None


def confirm_password(account: dict, password: str) -> bool:
    """Step-up check before an approval or authorization."""
    return bool(account) and check_password_hash(account["password_hash"], password or "")


# ---------------------------------------------------------------- session helpers

def start_session(session, account: dict) -> None:
    session.pop("clinician_id", None)
    session["clinician_id"] = account["id"]
    session["clinician_auth_at"] = time.time()
    session["csrf"] = secrets.token_urlsafe(32)


def end_session(session) -> None:
    session.pop("clinician_id", None)
    session.pop("clinician_auth_at", None)


def current(session) -> dict | None:
    """The logged-in clinician, or None when absent, expired, inactive or deleted."""
    clinician_id = session.get("clinician_id")
    started = session.get("clinician_auth_at")
    if clinician_id is None or started is None:
        return None
    if time.time() - float(started) > SESSION_MAX_AGE_SECONDS:
        end_session(session)
        return None
    account = rx_store.clinician(clinician_id)
    if account is None or not account["active"]:
        end_session(session)
        return None
    return account


def csrf_token(session) -> str:
    token = session.get("csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf"] = token
    return token


def csrf_valid(session, submitted: str | None) -> bool:
    expected = session.get("csrf")
    return bool(expected and submitted) and hmac.compare_digest(str(expected), str(submitted))


def secret_key_is_safe(app) -> bool:
    """Clinician features refuse to run with the built-in development secret key."""
    return app.testing or app.secret_key not in DEFAULT_SECRET_KEYS
