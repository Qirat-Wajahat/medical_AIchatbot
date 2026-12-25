"""Flask routes for prescription drafts (patient side) and the clinician portal.

Patient side
    POST /prescriptions/draft                 prepare a pending-review draft from this consultation
    GET  /prescriptions/<id>                  view a draft or prescription (own consultation only)
    GET  /prescriptions/<id>/draft.pdf        draft document, always watermarked PENDING REVIEW
    GET  /prescriptions/<id>/authorized.pdf   final document, only after clinician authorization
    GET  /prescriptions/verify/<code>         public check of a printed verification code

Clinician portal (login required; accounts are created with app/tools/manage_clinicians.py)
    /clinician/login, /clinician/logout, /clinician/ (queue)
    /clinician/prescriptions/<id>             review; authorize / reject / amend (POST)
    /clinician/protocols                      approve or revoke exact protocol versions (POST)

Every state change re-checks the server-side record; nothing in a form is trusted
except the clinician's own decisions.
"""

from __future__ import annotations

import functools
import logging

from flask import Blueprint, Response, abort, current_app, redirect, render_template, request, session, url_for

from app.clinical import clinical_knowledge as ck
from app.prescriptions import clinician_auth
from app.clinical import consultation
from app.prescriptions import prescription_engine
from app.prescriptions import prescription_pdf
from app.prescriptions import rx_store
from app.conversation import symptom_tracker

bp = Blueprint("prescriptions", __name__)
log = logging.getLogger(__name__)

_MAX_TRANSCRIPT_MESSAGES = 40


def _message(title: str, text: str, status: int, *, kind: str = "info", links=None):
    return render_template("rx_message.html", title=title, text=text, kind=kind, links=links or []), status


# ---------------------------------------------------------------- patient side

def _session_state():
    cons = consultation.ensure(session.get("consultation"))
    if session.get("user_name") and not cons["profile"].get("name"):
        cons["profile"]["name"] = session["user_name"]
    record = symptom_tracker.ensure_record(session.get("symptom_record"))
    context = session.get("symptom_context") or {}
    signals = list(context.get("emergency_signals") or []) + list(context.get("suspected_emergency_signals") or [])
    return cons, record, signals


def _owns(rx: dict) -> bool:
    tokens = session.get("rx_access") or {}
    return rx_store.token_matches(rx["consultation_id"], tokens.get(rx["consultation_id"]))


def _can_view(rx: dict) -> bool:
    return clinician_auth.current(session) is not None or _owns(rx)


def _load_viewable(rx_id: str) -> dict:
    try:
        rx = rx_store.prescription(rx_id)
    except rx_store.StoreError:
        abort(503)
    if rx is None or not _can_view(rx):
        abort(404)          # the same answer for "missing" and "not yours"
    return rx


@bp.post("/prescriptions/draft")
def create_draft():
    if not clinician_auth.csrf_valid(session, request.form.get("csrf")):
        return _message("Request expired", "This page has expired. Please go back to the chat and try again.",
                        400, kind="error", links=[("/", "Back to the chat")])
    cons, record, signals = _session_state()
    assessment = consultation.assess(cons, record)
    plan = consultation.plan(cons, assessment, record, signals)
    decision = plan["rx"]
    if not decision["eligible"]:
        return render_template("rx_blocked.html", blockers=decision["blockers"],
                               excluded=decision["excluded"]), 409

    signature = consultation.signature(cons, record)
    existing = (session.get("rx_by_signature") or {}).get(signature)
    if existing:
        return redirect(url_for("prescriptions.view", rx_id=existing))

    draft = prescription_engine.build_draft(cons, record, assessment, plan, decision)
    transcript = [m["text"] for m in session.get("chat_history") or [] if m.get("role") == "user"]
    snapshot = {"profile": cons["profile"], "symptoms": symptom_tracker.summary_lines(record),
                "findings": assessment["findings"], "contradictions": cons.get("contradictions") or [],
                "assessment": [p["label"] for p in assessment["patterns"]],
                "unknown": assessment["unknown"], "patient_messages": transcript[-_MAX_TRANSCRIPT_MESSAGES:]}
    token = rx_store.new_access_token()
    try:
        rx = rx_store.create_draft(snapshot, draft, token)
    except rx_store.StoreError:
        log.exception("prescription database unavailable")
        return _message("Service unavailable",
                        "The prescription service is unavailable right now, so your draft was not saved. Your "
                        "consultation is still in this conversation; please try again in a few minutes.",
                        503, kind="error", links=[("/", "Back to the chat")])
    access = dict(session.get("rx_access") or {})
    access[rx["consultation_id"]] = token
    session["rx_access"] = access
    by_signature = dict(session.get("rx_by_signature") or {})
    by_signature[signature] = rx["id"]
    session["rx_by_signature"] = by_signature
    return redirect(url_for("prescriptions.view", rx_id=rx["id"]))


@bp.get("/prescriptions/<rx_id>")
def view(rx_id):
    rx = _load_viewable(rx_id)
    clinician = rx_store.clinician(rx.get("authorized_by"))
    return render_template("prescription_view.html", rx=rx, draft=rx["draft"], clinician=clinician,
                           code=rx_store.verification_code(rx) if rx["status"] == rx_store.STATUS_AUTHORIZED else None,
                           columns=_COLUMNS, required=ck.REQUIRED_RX_FIELDS)


_COLUMNS = (("medicine", "Generic medicine"), ("brand", "Brand"), ("formulation", "Formulation"),
            ("strength", "Strength"), ("dose", "Dose"), ("route", "Route"), ("frequency", "Frequency"),
            ("duration", "Duration"))


def _pdf_response(pdf: bytes, filename: str) -> Response:
    response = Response(pdf, mimetype="application/pdf")
    response.headers["Content-Disposition"] = f'inline; filename="{filename}"'
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.get("/prescriptions/<rx_id>/draft.pdf")
def draft_pdf(rx_id):
    rx = _load_viewable(rx_id)
    try:
        snapshot = rx_store.consultation_snapshot(rx["consultation_id"])
        pdf = prescription_pdf.render_draft(rx, snapshot)
        prescription_pdf.write(pdf, rx, "draft")
    except Exception:  # noqa: BLE001 - any generator failure must fail safely
        log.exception("draft document generation failed for %s", rx_id)
        return _message("Document not available",
                        "The prescription document could not be created. Your draft is saved and nothing was "
                        "lost; please try again later.", 500, kind="error",
                        links=[(url_for("prescriptions.view", rx_id=rx_id), "Back to the draft")])
    return _pdf_response(pdf, f"prescription-draft-{rx['id'][:8]}-v{rx['version']}.pdf")


@bp.get("/prescriptions/<rx_id>/authorized.pdf")
def authorized_pdf(rx_id):
    rx = _load_viewable(rx_id)
    if rx["status"] != rx_store.STATUS_AUTHORIZED:
        return _message("Not authorized",
                        "This prescription has not been authorized by a clinician, so no final prescription "
                        "document exists. Only the pending-review draft is available.", 409, kind="error",
                        links=[(url_for("prescriptions.view", rx_id=rx_id), "Back to the draft")])
    try:
        clinician = rx_store.clinician(rx["authorized_by"])
        snapshot = rx_store.consultation_snapshot(rx["consultation_id"])
        pdf = prescription_pdf.render_authorized(rx, clinician, snapshot)
        prescription_pdf.write(pdf, rx, "authorized")
    except Exception:  # noqa: BLE001
        log.exception("authorized document generation failed for %s", rx_id)
        return _message("Document not available",
                        "The prescription document could not be created. The authorized prescription is saved; "
                        "please try again later.", 500, kind="error",
                        links=[(url_for("prescriptions.view", rx_id=rx_id), "Back to the prescription")])
    return _pdf_response(pdf, f"prescription-{rx['id'][:8]}-v{rx['version']}.pdf")


@bp.get("/prescriptions/verify/<code>")
def verify(code):
    try:
        rx = rx_store.find_by_verification_code(code)
    except rx_store.StoreError:
        abort(503)
    clinician = rx_store.clinician(rx["authorized_by"]) if rx else None
    return render_template("rx_verify.html", rx=rx, clinician=clinician, code=code), (200 if rx else 404)


# ---------------------------------------------------------------- clinician portal

def _portal_available():
    if not clinician_auth.secret_key_is_safe(current_app):
        return _message("Clinician portal disabled",
                        "The clinician portal is disabled because the server is using the built-in development "
                        "secret key. Set FLASK_SECRET_KEY first.", 503, kind="error")
    return None


def clinician_required(view_func):
    @functools.wraps(view_func)
    def wrapper(*args, **kwargs):
        blocked = _portal_available()
        if blocked:
            return blocked
        account = clinician_auth.current(session)
        if account is None:
            if request.method == "GET":
                return redirect(url_for("prescriptions.login", next=request.path))
            return _message("Login required", "Your clinician session is missing or has expired. Please log in "
                            "again; nothing was changed.", 401, kind="error",
                            links=[(url_for("prescriptions.login"), "Clinician login")])
        if request.method == "POST" and not clinician_auth.csrf_valid(session, request.form.get("csrf")):
            return _message("Request expired", "This form has expired. Reload the page and try again; nothing "
                            "was changed.", 400, kind="error")
        return view_func(account, *args, **kwargs)
    return wrapper


@bp.route("/clinician/login", methods=["GET", "POST"])
def login():
    blocked = _portal_available()
    if blocked:
        return blocked
    error = None
    if request.method == "POST":
        account, code = clinician_auth.login(request.form.get("username", ""), request.form.get("password", ""))
        if account:
            clinician_auth.start_session(session, account)
            target = request.args.get("next") or ""
            if not target.startswith("/clinician/"):
                target = url_for("prescriptions.queue")
            return redirect(target)
        error = {"locked": "This account is temporarily locked after repeated failed attempts.",
                 "inactive": "This account is not active."}.get(code, "The username or password is not correct.")
    return render_template("clinician_login.html", error=error), (401 if error else 200)


@bp.post("/clinician/logout")
def logout():
    clinician_auth.end_session(session)
    return redirect(url_for("prescriptions.login"))


@bp.get("/clinician/")
@clinician_required
def queue(account):
    return render_template("clinician_queue.html", account=account,
                           pending=rx_store.prescriptions(rx_store.STATUS_PENDING),
                           recent=[rx for rx in rx_store.prescriptions() if rx["status"] != rx_store.STATUS_PENDING][:20],
                           can_authorize=clinician_auth.can_authorize(account),
                           csrf=clinician_auth.csrf_token(session))


def _review_page(account, rx, *, error=None, status=200):
    snapshot = rx_store.consultation_snapshot(rx["consultation_id"])
    clinician = rx_store.clinician(rx.get("authorized_by"))
    history = rx_store.audit_entries(f"rx:{rx['id']}")
    return render_template("clinician_review.html", account=account, rx=rx, draft=rx["draft"],
                           snapshot=(snapshot or {}).get("snapshot") or {}, clinician=clinician, history=history,
                           missing=prescription_engine.missing_required_fields(rx["draft"]), columns=_COLUMNS,
                           can_authorize=clinician_auth.can_authorize(account), error=error,
                           csrf=clinician_auth.csrf_token(session),
                           code=rx_store.verification_code(rx) if rx["status"] == rx_store.STATUS_AUTHORIZED else None
                           ), status


def _rx_or_404(rx_id):
    rx = rx_store.prescription(rx_id)
    if rx is None:
        abort(404)
    return rx


@bp.get("/clinician/prescriptions/<rx_id>")
@clinician_required
def review(account, rx_id):
    return _review_page(account, _rx_or_404(rx_id))


@bp.post("/clinician/prescriptions/<rx_id>/authorize")
@clinician_required
def authorize(account, rx_id):
    rx = _rx_or_404(rx_id)
    if not clinician_auth.can_authorize(account):
        rx_store.audit(f"clinician:{account['id']}", "authorization_refused", f"rx:{rx_id}",
                       {"reason": "registration not checked"})
        return _review_page(account, rx, error="Your registration has not been checked by an administrator, so "
                            "you cannot authorize prescriptions.", status=403)
    if not clinician_auth.confirm_password(account, request.form.get("password", "")):
        rx_store.audit(f"clinician:{account['id']}", "authorization_refused", f"rx:{rx_id}",
                       {"reason": "password check failed"})
        return _review_page(account, rx, error="Password not confirmed. The prescription was not authorized.",
                            status=403)
    if request.form.get("attest") != "yes":
        return _review_page(account, rx, error="Please confirm that you have reviewed the consultation and take "
                            "clinical responsibility.", status=422)
    missing = prescription_engine.missing_required_fields(rx["draft"])
    if missing:
        rx_store.audit(f"clinician:{account['id']}", "authorization_refused", f"rx:{rx_id}",
                       {"reason": "incomplete", "missing": missing})
        return _review_page(account, rx, error="This prescription is incomplete and cannot be authorized: "
                            + ", ".join(missing) + ".", status=422)
    try:
        rx_store.authorize(rx_id, account["id"], request.form.get("content_hash", ""),
                           diagnosis_confirmed=request.form.get("confirm_diagnosis") == "yes")
    except ValueError as error:
        reason = {"not_pending": "Only a prescription pending review can be authorized.",
                  "tampered": "The stored prescription failed its integrity check and cannot be authorized.",
                  "changed": "The prescription changed after you opened it. Review the current version."}.get(
                      str(error), "The prescription could not be authorized.")
        return _review_page(account, _rx_or_404(rx_id), error=reason, status=409)
    return redirect(url_for("prescriptions.review", rx_id=rx_id))


@bp.post("/clinician/prescriptions/<rx_id>/reject")
@clinician_required
def reject(account, rx_id):
    rx = _rx_or_404(rx_id)
    reason = (request.form.get("reason") or "").strip()
    if not reason:
        return _review_page(account, rx, error="Please give a reason for rejecting the draft.", status=422)
    try:
        rx_store.reject(rx_id, account["id"], reason[:1000])
    except ValueError:
        return _review_page(account, rx, error="Only a prescription pending review can be rejected.", status=409)
    return redirect(url_for("prescriptions.review", rx_id=rx_id))


@bp.post("/clinician/prescriptions/<rx_id>/amend")
@clinician_required
def amend(account, rx_id):
    rx = _rx_or_404(rx_id)
    note = (request.form.get("note") or "").strip()
    if not clinician_auth.can_authorize(account) or not clinician_auth.confirm_password(
            account, request.form.get("password", "")):
        return _review_page(account, rx, error="Amendments need a checked registration and your password.",
                            status=403)
    if not note:
        return _review_page(account, rx, error="Please describe the amendment.", status=422)
    remove = set(request.form.getlist("remove"))
    draft = dict(rx["draft"])
    kept = [item for item in draft.get("items") or [] if item["ingredient"] not in remove]
    if not kept:
        return _review_page(account, rx, error="An amendment must keep at least one medicine line; reject the "
                            "draft instead.", status=422)
    draft["items"] = kept
    draft["excluded"] = list(draft.get("excluded") or []) + [
        {"ingredient": item["ingredient"], "medicine": item["medicine"],
         "reasons": [{"code": "CLINICIAN_REMOVED", "text": f"Removed by clinician: {note}"}]}
        for item in rx["draft"].get("items") or [] if item["ingredient"] in remove]
    draft["amendment_note"] = note
    try:
        new_rx = rx_store.amend(rx_id, account["id"], draft, note[:1000])
    except ValueError:
        return _review_page(account, rx, error="This prescription can no longer be amended.", status=409)
    return redirect(url_for("prescriptions.review", rx_id=new_rx["id"]))


@bp.get("/clinician/protocols")
@clinician_required
def protocols(account):
    rows = []
    for protocol in ck.protocols().get("protocols") or []:
        options = protocol.get("medicine_options") or []
        try:
            approval = ck.protocol_approval(protocol)
        except rx_store.StoreError:
            approval = None
        rows.append({"protocol": protocol, "hash": ck.protocol_hash(protocol), "approval": approval,
                     "complete": [o for o in options if ck.option_complete(o)],
                     "incomplete": [(o.get("ingredient"), ck.missing_rx_fields(o)) for o in options
                                    if not ck.option_complete(o)]})
    return render_template("clinician_protocols.html", account=account, rows=rows,
                           review_status=(ck.protocols().get("meta") or {}).get("review_status", ""),
                           can_authorize=clinician_auth.can_authorize(account),
                           csrf=clinician_auth.csrf_token(session), error=request.args.get("error"))


def _protocol_or_404(protocol_id):
    protocol = next((p for p in ck.protocols().get("protocols") or [] if p["id"] == protocol_id), None)
    if protocol is None:
        abort(404)
    return protocol


@bp.post("/clinician/protocols/<protocol_id>/approve")
@clinician_required
def approve_protocol(account, protocol_id):
    protocol = _protocol_or_404(protocol_id)
    if not clinician_auth.can_authorize(account):
        return redirect(url_for("prescriptions.protocols", error="registration"))
    if not clinician_auth.confirm_password(account, request.form.get("password", "")):
        return redirect(url_for("prescriptions.protocols", error="password"))
    if request.form.get("attest") != "yes":
        return redirect(url_for("prescriptions.protocols", error="attest"))
    if request.form.get("content_hash") != ck.protocol_hash(protocol):
        return redirect(url_for("prescriptions.protocols", error="changed"))
    rx_store.approve_protocol(protocol_id, ck.protocol_hash(protocol), account["id"])
    return redirect(url_for("prescriptions.protocols"))


@bp.post("/clinician/protocols/<protocol_id>/revoke")
@clinician_required
def revoke_protocol(account, protocol_id):
    _protocol_or_404(protocol_id)
    rx_store.revoke_protocol(protocol_id, account["id"])
    return redirect(url_for("prescriptions.protocols"))


@bp.errorhandler(503)
def _unavailable(_error):
    return _message("Service unavailable", "The prescription service is unavailable right now. Please try again "
                    "later.", 503, kind="error")
