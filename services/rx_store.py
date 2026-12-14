"""Server-side storage for the prescription workflow (SQLite, standard library only).

The chat itself stays in the signed session cookie. Only what a clinician must
review is stored here, and only when the patient asks for a prescription draft:

    clinicians            accounts that may approve protocols and authorize prescriptions
    protocol_approvals    a clinician's approval of ONE exact protocol version (content hash)
    consultations         the consultation snapshot a draft was prepared from
    prescriptions         drafts and their versions; status pending_review | authorized |
                          rejected | superseded
    audit_log             append-only, hash-chained record of every state change

Integrity rules are enforced by the database itself (triggers), so application
code cannot silently change an authorized prescription or rewrite history:
  * an authorized prescription's content, clinician and timestamp are immutable;
    its status may only move to "superseded" (by an auditable amendment);
  * prescriptions are never deleted;
  * audit entries can be neither updated nor deleted.

The database path comes from ANNA_DB_PATH (default: instance/anna_balla.db).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(_BASE_DIR, "instance", "anna_balla.db")

_INIT_LOCK = threading.Lock()
_INITIALISED: set[str] = set()

STATUS_PENDING = "pending_review"
STATUS_AUTHORIZED = "authorized"
STATUS_REJECTED = "rejected"
STATUS_SUPERSEDED = "superseded"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clinicians (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    full_name TEXT NOT NULL,
    registration_council TEXT NOT NULL,
    registration_number TEXT NOT NULL,
    registration_verified_by TEXT,
    registration_verified_on TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    failed_logins INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS protocol_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    protocol_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    clinician_id INTEGER NOT NULL REFERENCES clinicians(id),
    approved_at TEXT NOT NULL,
    revoked_at TEXT,
    revoked_by INTEGER REFERENCES clinicians(id)
);

CREATE TABLE IF NOT EXISTS consultations (
    id TEXT PRIMARY KEY,
    access_token_hash TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prescriptions (
    id TEXT PRIMARY KEY,
    series_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    consultation_id TEXT NOT NULL REFERENCES consultations(id),
    status TEXT NOT NULL CHECK (status IN ('pending_review', 'authorized', 'rejected', 'superseded')),
    draft_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL,
    supersedes TEXT REFERENCES prescriptions(id),
    amendment_note TEXT,
    authorized_by INTEGER REFERENCES clinicians(id),
    authorized_at TEXT,
    diagnosis_confirmed INTEGER NOT NULL DEFAULT 0,
    rejected_by INTEGER REFERENCES clinicians(id),
    rejected_at TEXT,
    rejection_reason TEXT,
    UNIQUE (series_id, version)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    object_id TEXT,
    details_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;

CREATE TRIGGER IF NOT EXISTS rx_no_delete BEFORE DELETE ON prescriptions
BEGIN SELECT RAISE(ABORT, 'prescriptions are never deleted'); END;

CREATE TRIGGER IF NOT EXISTS rx_content_frozen BEFORE UPDATE ON prescriptions
WHEN NEW.draft_json IS NOT OLD.draft_json OR NEW.content_hash IS NOT OLD.content_hash
     OR NEW.consultation_id IS NOT OLD.consultation_id OR NEW.series_id IS NOT OLD.series_id
     OR NEW.version IS NOT OLD.version
BEGIN SELECT RAISE(ABORT, 'prescription content cannot be changed; create an amendment'); END;

CREATE TRIGGER IF NOT EXISTS rx_authorized_frozen BEFORE UPDATE ON prescriptions
WHEN OLD.status = 'authorized' AND (
        NEW.status NOT IN ('authorized', 'superseded')
        OR NEW.authorized_by IS NOT OLD.authorized_by
        OR NEW.authorized_at IS NOT OLD.authorized_at
        OR NEW.diagnosis_confirmed IS NOT OLD.diagnosis_confirmed)
BEGIN SELECT RAISE(ABORT, 'an authorized prescription is immutable'); END;

CREATE TRIGGER IF NOT EXISTS rx_closed_frozen BEFORE UPDATE ON prescriptions
WHEN OLD.status IN ('rejected', 'superseded') AND NEW.status IS NOT OLD.status
BEGIN SELECT RAISE(ABORT, 'a closed prescription cannot change status'); END;

CREATE TRIGGER IF NOT EXISTS rx_authorize_complete BEFORE UPDATE ON prescriptions
WHEN NEW.status = 'authorized' AND OLD.status = 'pending_review'
     AND (NEW.authorized_by IS NULL OR NEW.authorized_at IS NULL)
BEGIN SELECT RAISE(ABORT, 'authorization requires a clinician and a timestamp'); END;
"""


class StoreError(RuntimeError):
    """Raised when the prescription database cannot be used."""


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def db_path() -> str:
    if os.environ.get("ANNA_DB_PATH"):
        return os.environ["ANNA_DB_PATH"]
    if os.environ.get("VERCEL"):
        # Vercel functions can write only to /tmp, which is temporary and per instance:
        # review requests saved there do not persist. Use a real database for production.
        return "/tmp/anna_balla.db"
    return DEFAULT_DB_PATH


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _connect(path: str) -> sqlite3.Connection:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def _ensure_schema(path: str) -> None:
    if path in _INITIALISED:
        return
    with _INIT_LOCK:
        if path in _INITIALISED:
            return
        conn = _connect(path)
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
        finally:
            conn.close()
        _INITIALISED.add(path)


@contextmanager
def connection(write: bool = False):
    """A connection; with ``write`` the block runs in one IMMEDIATE transaction."""
    path = db_path()
    try:
        _ensure_schema(path)
        conn = _connect(path)
    except sqlite3.Error as error:
        raise StoreError(f"database unavailable: {error}") from error
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        if write:
            conn.execute("COMMIT")
    except BaseException:
        if write and conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------- audit log

def _audit(conn: sqlite3.Connection, actor: str, action: str, object_id: str | None, details: dict) -> None:
    row = conn.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev_hash = row["hash"] if row else "GENESIS"
    at = now_utc()
    details_json = canonical(details)
    digest = sha256(canonical([prev_hash, at, actor, action, object_id, details_json]))
    conn.execute("INSERT INTO audit_log (at, actor, action, object_id, details_json, prev_hash, hash) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?)", (at, actor, action, object_id, details_json, prev_hash, digest))


def audit(actor: str, action: str, object_id: str | None = None, details: dict | None = None) -> None:
    with connection(write=True) as conn:
        _audit(conn, actor, action, object_id, details or {})


def audit_entries(object_id: str | None = None) -> list[dict]:
    with connection() as conn:
        if object_id is None:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        else:
            rows = conn.execute("SELECT * FROM audit_log WHERE object_id = ? ORDER BY id", (object_id,)).fetchall()
    return [dict(row) for row in rows]


def verify_audit_chain() -> bool:
    """True when every audit entry links to the one before it and its hash is intact."""
    prev = "GENESIS"
    for entry in audit_entries():
        expected = sha256(canonical([entry["prev_hash"], entry["at"], entry["actor"], entry["action"],
                                     entry["object_id"], entry["details_json"]]))
        if entry["prev_hash"] != prev or entry["hash"] != expected:
            return False
        prev = entry["hash"]
    return True


# ---------------------------------------------------------------- clinicians

def create_clinician(username: str, password_hash: str, full_name: str, council: str,
                     registration_number: str) -> int:
    with connection(write=True) as conn:
        cur = conn.execute(
            "INSERT INTO clinicians (username, password_hash, full_name, registration_council, "
            "registration_number, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (username, password_hash, full_name, council, registration_number, now_utc()))
        clinician_id = cur.lastrowid
        _audit(conn, "admin", "clinician_created", f"clinician:{clinician_id}",
               {"username": username, "full_name": full_name, "council": council,
                "registration_number": registration_number})
    return clinician_id


def record_registration_check(clinician_id: int, verified_by: str) -> None:
    """Record that an administrator checked the clinician's registration with the council."""
    with connection(write=True) as conn:
        conn.execute("UPDATE clinicians SET registration_verified_by = ?, registration_verified_on = ? "
                     "WHERE id = ?", (verified_by, now_utc(), clinician_id))
        _audit(conn, f"admin:{verified_by}", "registration_checked", f"clinician:{clinician_id}", {})


def set_clinician_active(clinician_id: int, active: bool, actor: str) -> None:
    with connection(write=True) as conn:
        conn.execute("UPDATE clinicians SET active = ? WHERE id = ?", (1 if active else 0, clinician_id))
        _audit(conn, actor, "clinician_activated" if active else "clinician_deactivated",
               f"clinician:{clinician_id}", {})


def clinician(clinician_id: int | None) -> dict | None:
    if clinician_id is None:
        return None
    with connection() as conn:
        row = conn.execute("SELECT * FROM clinicians WHERE id = ?", (clinician_id,)).fetchone()
    return dict(row) if row else None


def clinician_by_username(username: str) -> dict | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM clinicians WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def record_login_result(clinician_id: int, ok: bool, locked_until: str | None = None) -> None:
    with connection(write=True) as conn:
        if ok:
            conn.execute("UPDATE clinicians SET failed_logins = 0, locked_until = NULL WHERE id = ?",
                         (clinician_id,))
        else:
            conn.execute("UPDATE clinicians SET failed_logins = failed_logins + 1, locked_until = ? "
                         "WHERE id = ?", (locked_until, clinician_id))
        _audit(conn, f"clinician:{clinician_id}", "login_success" if ok else "login_failed",
               f"clinician:{clinician_id}", {})


# ---------------------------------------------------------------- protocol approvals

def approve_protocol(protocol_id: str, content_hash: str, clinician_id: int) -> None:
    with connection(write=True) as conn:
        conn.execute("UPDATE protocol_approvals SET revoked_at = ?, revoked_by = ? "
                     "WHERE protocol_id = ? AND revoked_at IS NULL AND content_hash != ?",
                     (now_utc(), clinician_id, protocol_id, content_hash))
        existing = conn.execute("SELECT id FROM protocol_approvals WHERE protocol_id = ? AND content_hash = ? "
                                "AND revoked_at IS NULL", (protocol_id, content_hash)).fetchone()
        if existing is None:
            conn.execute("INSERT INTO protocol_approvals (protocol_id, content_hash, clinician_id, approved_at) "
                         "VALUES (?, ?, ?, ?)", (protocol_id, content_hash, clinician_id, now_utc()))
        _audit(conn, f"clinician:{clinician_id}", "protocol_approved", f"protocol:{protocol_id}",
               {"content_hash": content_hash})


def revoke_protocol(protocol_id: str, clinician_id: int) -> None:
    with connection(write=True) as conn:
        conn.execute("UPDATE protocol_approvals SET revoked_at = ?, revoked_by = ? "
                     "WHERE protocol_id = ? AND revoked_at IS NULL", (now_utc(), clinician_id, protocol_id))
        _audit(conn, f"clinician:{clinician_id}", "protocol_revoked", f"protocol:{protocol_id}", {})


def protocol_approval(protocol_id: str, content_hash: str) -> dict | None:
    """The active approval of exactly this protocol content, with the approving clinician."""
    with connection() as conn:
        row = conn.execute(
            "SELECT a.*, c.full_name, c.registration_council, c.registration_number, c.active, "
            "c.registration_verified_by FROM protocol_approvals a JOIN clinicians c ON c.id = a.clinician_id "
            "WHERE a.protocol_id = ? AND a.content_hash = ? AND a.revoked_at IS NULL "
            "ORDER BY a.id DESC LIMIT 1", (protocol_id, content_hash)).fetchone()
    if row is None or not row["active"] or not row["registration_verified_by"]:
        return None
    return dict(row)


# ---------------------------------------------------------------- consultations and prescriptions

def new_access_token() -> str:
    return uuid.uuid4().hex + uuid.uuid4().hex


def create_draft(snapshot: dict, draft: dict, access_token: str) -> dict:
    """Store the consultation snapshot and a pending-review draft (version 1)."""
    consultation_id = uuid.uuid4().hex
    rx_id = uuid.uuid4().hex
    draft_json = canonical(draft)
    content_hash = sha256(draft_json)
    at = now_utc()
    with connection(write=True) as conn:
        conn.execute("INSERT INTO consultations (id, access_token_hash, snapshot_json, created_at) "
                     "VALUES (?, ?, ?, ?)", (consultation_id, sha256(access_token), canonical(snapshot), at))
        conn.execute("INSERT INTO prescriptions (id, series_id, version, consultation_id, status, draft_json, "
                     "content_hash, created_at, created_by) VALUES (?, ?, 1, ?, ?, ?, ?, ?, 'system')",
                     (rx_id, rx_id, consultation_id, STATUS_PENDING, draft_json, content_hash, at))
        _audit(conn, "patient-session", "draft_created", f"rx:{rx_id}",
               {"consultation_id": consultation_id, "content_hash": content_hash,
                "protocol_id": draft.get("protocol", {}).get("id")})
    return prescription(rx_id)


def _row_to_rx(row) -> dict:
    rx = dict(row)
    rx["draft"] = json.loads(rx["draft_json"])
    rx["hash_intact"] = sha256(rx["draft_json"]) == rx["content_hash"]
    return rx


def prescription(rx_id: str) -> dict | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
    return _row_to_rx(row) if row else None


def prescriptions(status: str | None = None) -> list[dict]:
    with connection() as conn:
        if status:
            rows = conn.execute("SELECT * FROM prescriptions WHERE status = ? ORDER BY created_at DESC",
                                (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM prescriptions ORDER BY created_at DESC").fetchall()
    return [_row_to_rx(row) for row in rows]


def consultation_snapshot(consultation_id: str) -> dict | None:
    with connection() as conn:
        row = conn.execute("SELECT * FROM consultations WHERE id = ?", (consultation_id,)).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "created_at": row["created_at"], "snapshot": json.loads(row["snapshot_json"])}


def token_matches(consultation_id: str, access_token: str | None) -> bool:
    if not access_token:
        return False
    with connection() as conn:
        row = conn.execute("SELECT access_token_hash FROM consultations WHERE id = ?", (consultation_id,)).fetchone()
    return bool(row) and row["access_token_hash"] == sha256(access_token)


def authorize(rx_id: str, clinician_id: int, expected_hash: str, diagnosis_confirmed: bool) -> dict:
    """Mark a pending draft authorized. Raises ValueError when it is not in a state to be authorized."""
    with connection(write=True) as conn:
        row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
        if row is None:
            raise ValueError("not_found")
        if row["status"] != STATUS_PENDING:
            raise ValueError("not_pending")
        if sha256(row["draft_json"]) != row["content_hash"]:
            raise ValueError("tampered")
        if row["content_hash"] != expected_hash:
            raise ValueError("changed")
        at = now_utc()
        conn.execute("UPDATE prescriptions SET status = ?, authorized_by = ?, authorized_at = ?, "
                     "diagnosis_confirmed = ? WHERE id = ?",
                     (STATUS_AUTHORIZED, clinician_id, at, 1 if diagnosis_confirmed else 0, rx_id))
        _audit(conn, f"clinician:{clinician_id}", "prescription_authorized", f"rx:{rx_id}",
               {"content_hash": row["content_hash"], "authorized_at": at,
                "diagnosis_confirmed": bool(diagnosis_confirmed)})
    return prescription(rx_id)


def reject(rx_id: str, clinician_id: int, reason: str) -> dict:
    with connection(write=True) as conn:
        row = conn.execute("SELECT status FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
        if row is None:
            raise ValueError("not_found")
        if row["status"] != STATUS_PENDING:
            raise ValueError("not_pending")
        conn.execute("UPDATE prescriptions SET status = ?, rejected_by = ?, rejected_at = ?, rejection_reason = ? "
                     "WHERE id = ?", (STATUS_REJECTED, clinician_id, now_utc(), reason, rx_id))
        _audit(conn, f"clinician:{clinician_id}", "prescription_rejected", f"rx:{rx_id}", {"reason": reason})
    return prescription(rx_id)


def amend(rx_id: str, clinician_id: int, new_draft: dict, note: str) -> dict:
    """Supersede a pending or authorized prescription with a new pending version."""
    with connection(write=True) as conn:
        row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
        if row is None:
            raise ValueError("not_found")
        if row["status"] not in (STATUS_PENDING, STATUS_AUTHORIZED):
            raise ValueError("not_amendable")
        new_id = uuid.uuid4().hex
        draft_json = canonical(new_draft)
        content_hash = sha256(draft_json)
        conn.execute("UPDATE prescriptions SET status = ? WHERE id = ?", (STATUS_SUPERSEDED, rx_id))
        conn.execute("INSERT INTO prescriptions (id, series_id, version, consultation_id, status, draft_json, "
                     "content_hash, created_at, created_by, supersedes, amendment_note) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (new_id, row["series_id"], row["version"] + 1, row["consultation_id"], STATUS_PENDING,
                      draft_json, content_hash, now_utc(), f"clinician:{clinician_id}", rx_id, note))
        _audit(conn, f"clinician:{clinician_id}", "prescription_amended", f"rx:{rx_id}",
               {"new_id": new_id, "new_hash": content_hash, "previous_status": row["status"], "note": note})
        _audit(conn, f"clinician:{clinician_id}", "draft_created", f"rx:{new_id}",
               {"supersedes": rx_id, "content_hash": content_hash})
    return prescription(new_id)


def verification_code(rx: dict) -> str:
    """Short public code printed on an authorized prescription; resolves only to that exact version."""
    return f"{rx['id'][:8]}-{rx['content_hash'][:12]}".upper()


def find_by_verification_code(code: str) -> dict | None:
    code = (code or "").strip().lower()
    prefix, _, hash_part = code.partition("-")
    if len(prefix) != 8 or len(hash_part) != 12:
        return None
    with connection() as conn:
        row = conn.execute("SELECT * FROM prescriptions WHERE substr(id, 1, 8) = ? AND substr(content_hash, 1, 12) = ?",
                           (prefix, hash_part)).fetchone()
    return _row_to_rx(row) if row else None
