"""Privacy for conversations: encrypted session cookies, and redaction before text leaves the server."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import secrets
import zlib

from cryptography.fernet import Fernet, InvalidToken
from flask.json.tag import TaggedJSONSerializer
from flask.sessions import SecureCookieSessionInterface
from itsdangerous import BadSignature

from app import ROOT_DIR

logger = logging.getLogger(__name__)
_tagged = TaggedJSONSerializer()


class _EncryptedSerializer:
    """Same interface as the signer Flask uses, but the content is encrypted (AES-128-CBC with HMAC-SHA256),
    so the health information in the cookie cannot be read on the patient's device or in a log."""

    def __init__(self, secret_key):
        key = secret_key.encode("utf-8") if isinstance(secret_key, str) else secret_key
        digest = hashlib.sha256(b"anna-balla-session-encryption\0" + key).digest()
        self._fernet = Fernet(base64.urlsafe_b64encode(digest))

    def dumps(self, value) -> str:
        return self._fernet.encrypt(zlib.compress(_tagged.dumps(value).encode("utf-8"), 9)).decode("ascii")

    def loads(self, token, max_age=None):
        try:
            return _tagged.loads(zlib.decompress(self._fernet.decrypt(token, ttl=max_age)).decode("utf-8"))
        except (InvalidToken, zlib.error, ValueError, TypeError) as error:
            raise BadSignature("unreadable session") from error


class EncryptedSessionInterface(SecureCookieSessionInterface):
    def get_signing_serializer(self, app):
        return _EncryptedSerializer(app.secret_key) if app.secret_key else None


def session_secret() -> str:
    """FLASK_SECRET_KEY, else a random key kept in instance/ so that chats survive a local restart. There is no
    built-in default: a key published in the source code would let anyone read or forge a session."""
    configured = os.environ.get("FLASK_SECRET_KEY", "").strip()
    if configured:
        return configured
    path = os.path.join(ROOT_DIR, "instance", "session_key")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path, "x", encoding="ascii") as handle:
                handle.write(secrets.token_urlsafe(48))
        except FileExistsError:
            pass
        with open(path, encoding="ascii") as handle:
            stored = handle.read().strip()
        if len(stored) >= 32:
            return stored
    except OSError:
        pass
    logger.warning("FLASK_SECRET_KEY is not set and instance/ is not writable: using a temporary key. Chats will "
                   "reset when this process restarts and will not work across several processes.")
    return secrets.token_urlsafe(48)


_REDACTIONS = (
    (re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), "[email]"),
    (re.compile(r"\b\d{5}-?\d{7}-?\d\b"), "[ID number]"),
    (re.compile(r"(?<![\w.])(?:\+|00)?\d(?:[\s().-]?\d){9,13}(?![\w.])"), "[phone number]"),
    # one word after "my name is", then further words only while they are capitalised ("Rabia Noor")
    (re.compile(r"\b((?i:my name is|i am called|mera naam))\s+[^\W\d_]+(?:\s+(?!I\b)[A-Z][^\W\d_]+){0,3}"), r"\1 [name]"),
)


def redact(text: str) -> str:
    """Remove contact details, ID numbers and introduced names before text goes to an external service."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def redact_value(value, names=()):
    """``redact`` for nested request payloads. ``names`` are also removed wherever they occur."""
    if isinstance(value, str):
        text = redact(value)
        for name in names:
            text = re.sub(rf"\b{re.escape(name)}\b", "[name]", text, flags=re.IGNORECASE)
        return text
    if isinstance(value, dict):
        return {key: redact_value(item, names) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item, names) for item in value]
    return value
