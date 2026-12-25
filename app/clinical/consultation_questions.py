"""Required consultation checks and clinical-pathway lookups.

Optional follow-up questions are generated from conversation context by the
configured language model. This module only keeps checks needed for warning
signs, symptom duration, and medicine/protocol safety.
"""

from __future__ import annotations

from app.clinical import clinical_knowledge as ck
from app.conversation import patient_profile
from app.prescriptions import prescription_engine
from app.conversation import symptom_tracker
from app.clinical import warning_signs

_SCREEN_LIMIT = 4

_FIELD_QUESTIONS = {
    "illness_medicines": "Have you taken any medicine for these symptoms so far, and if so, which one and when?",
    "allergies": "Do you have any allergies to medicines or anything else?",
    "age": "How old are you?",
    "regular_medicines": "Do you take any medicines regularly, including supplements?",
    "conditions": "Do you have any long-term medical conditions, such as diabetes, high blood pressure, asthma, "
                  "or kidney, liver, heart or stomach problems?",
    "pregnancy": "Are you pregnant, or is there any chance you could be?",
    "breastfeeding": "Are you breastfeeding?",
    "weight": "What is your weight?",
    "name": "May I have your full name? It is needed only for the prescription draft that a clinician will review.",
}
_FIELD_REASONS = {
    "illness_medicines": ("medicines already taken", "Avoids a double dose of the same ingredient."),
    "allergies": ("allergies", "Rules out any medicine you are allergic to."),
    "age": ("age", "The approved protocol applies only to an age range."),
    "regular_medicines": ("regular medicines", "Checks for interactions with the protocol's medicines."),
    "conditions": ("long-term conditions", "Some conditions make the protocol's medicines unsafe."),
    "pregnancy": ("pregnancy", "Some protocol medicines are not suitable in pregnancy."),
    "breastfeeding": ("breastfeeding", "The approved protocol excludes breastfeeding."),
    "weight": ("weight", "The approved protocol requires weight."),
    "name": ("patient name", "A clinician-reviewed prescription draft must identify the patient."),
    "onset": ("symptom duration", "Duration can change which care guidance applies."),
}


def pathways() -> dict:
    return ck.rules().get("pathways") or {}


def pathway_of(symptom_key: str) -> str | None:
    for pathway_id, spec in pathways().items():
        if symptom_key in (spec.get("symptoms") or []):
            return pathway_id
    return None


def _present(record: dict) -> list[str]:
    return [key for key in symptom_tracker.active_symptoms(record)
            if record["symptoms"][key]["status"] == "present"]


def active_pathways(record: dict) -> list[tuple[str, list[str]]]:
    """Return active pathways in the order the patient reported complaints."""
    order: list[str] = []
    order_index: dict[str, int] = {}
    members: dict[str, list[str]] = {}
    for key in _present(record):
        pathway_id = pathway_of(key) or "default"
        if pathway_id not in members:
            order_index[pathway_id] = len(order)
            order.append(pathway_id)
            members[pathway_id] = []
        members[pathway_id].append(key)
    order = sorted(order, key=lambda pathway_id: (pathway_id == "default", order_index[pathway_id]))
    return [(pathway_id, members[pathway_id]) for pathway_id in order]


def _applies(spec: dict, present: set[str]) -> bool:
    if spec.get("when_all") and not set(spec["when_all"]) <= present:
        return False
    if spec.get("when_any") and not set(spec["when_any"]) & present:
        return False
    if spec.get("when_none") and set(spec["when_none"]) & present:
        return False
    return True


def _main_onset_days(record: dict, keys) -> int | None:
    from app.clinical import consultation

    days = [consultation.onset_days(record["symptoms"][key].get("onset"))
            for key in keys if key in record["symptoms"]]
    days = [day for day in days if day is not None]
    return max(days) if days else None


def _condition_holds(spec: dict, present: set[str], record: dict, keys) -> bool:
    if not _applies(spec, present):
        return False
    if spec.get("min_onset_days") is not None:
        days = _main_onset_days(record, keys)
        if days is None or days < spec["min_onset_days"]:
            return False
    return True


def _known_feature(record: dict, key: str) -> bool:
    entry = record["symptoms"].get(key)
    return bool(entry) and entry.get("status") in ("present", "denied", "resolved", "past")


def mark_unreported_features_denied(record: dict) -> None:
    """Apply an explicit "no other symptoms" answer to pathway features."""
    for pathway_id, _keys in active_pathways(record):
        for question in (pathways().get(pathway_id) or {}).get("questions") or []:
            if question.get("type") == "features":
                features = question.get("features") or []
            elif question.get("type") == "symptom":
                features = [question.get("symptom")]
            else:
                continue
            for feature in features:
                if feature and feature not in record["symptoms"]:
                    symptom_tracker.add_symptom(record, feature, "denied")


def _question(qid: str, kind: str, text: str, reason: dict, **extra) -> dict:
    return {"id": qid, "kind": kind, "symptoms": [], "text": text,
            "reason": reason, "required": True, **extra}


def _warning_candidates(state: dict, record: dict, asked: set[str]) -> list[dict]:
    present = set(_present(record))
    unclear = warning_signs.unclear(state)
    if unclear:
        cid = unclear[0]
        if warning_signs.clarification_count(state, cid) == 0:
            return [_question(
                f"clarify:{cid}", "warning", warning_signs.clarify_text(cid),
                {"addresses": f"whether you have {warning_signs.short(cid)}", "affects": ["safety"],
                 "why": "Your answer could mean a harmless symptom or a warning sign.", "tier": "safety"},
                concepts=[cid], clarify=True)]

    pending: list[str] = []
    for pathway_id, keys in active_pathways(record):
        spec = pathways().get(pathway_id) or {}
        conditions = spec.get("warning_conditions") or {}
        for cid in spec.get("warning_signs") or []:
            if cid in (spec.get("detect_only") or []):
                continue
            if cid in conditions and not _condition_holds(conditions[cid], present, record, keys):
                continue
            if warning_signs.status(state, cid) is None and f"warning:{cid}" not in asked and cid not in pending:
                pending.append(cid)
    if not pending:
        return []

    first = pending[0]
    if not warning_signs.concept(first).get("screenable", True):
        group = [first]
    else:
        group = [cid for cid in pending if warning_signs.concept(cid).get("screenable", True)]
        group.sort(key=lambda cid: 0 if warning_signs.urgency(cid) == warning_signs.EMERGENCY else 1)
        group = group[:_SCREEN_LIMIT]
    reason = {"addresses": "warning signs: " + ", ".join(warning_signs.short(cid) for cid in group),
              "affects": ["safety"], "why": "A warning sign changes the advice to urgent care.",
              "tier": "safety"}
    return [_question("warning:" + "+".join(group), "warning", warning_signs.question_for(group), reason,
                      concepts=group)]


def _profile_question(field: str, tier: str, why: str) -> dict:
    if field == "pregnancy_breastfeeding":
        text = "Are you pregnant or breastfeeding, or could you be pregnant?"
        field_key = "pregnancy_breastfeeding"
    elif field in _FIELD_QUESTIONS:
        text = _FIELD_QUESTIONS[field]
        field_key = field
    else:
        raise ValueError(f"unsupported required profile field: {field}")
    what, default_why = _FIELD_REASONS.get(field, (field.replace("_", " "), why))
    return _question(f"profile:{field_key}", "profile", text,
                     {"addresses": what, "affects": ["treatment"], "why": why or default_why,
                      "tier": tier}, field=field_key)


def _treatment_candidate(state: dict, record: dict, asked: set[str], outlook: dict) -> list[dict]:
    profile = state["profile"]
    if state.get("medicine_checks_done"):
        return []
    if outlook.get("medicine_information"):
        fields = [field for field in ck.rules().get("general_medicine_safety_fields") or []
                  if profile.get(field, {}).get("status") == patient_profile.UNKNOWN
                  and f"profile:{field}" not in asked]
        if set(fields) >= {"illness_medicines", "allergies"} and "profile:medicines_allergies" not in asked:
            return [_question(
                "profile:medicines_allergies", "profile",
                "Have you taken any medicine for this yet, and do you have any allergies to medicines?",
                {"addresses": "medicines already taken and allergies", "affects": ["treatment"],
                 "why": "Avoids a double dose and rules out a medicine allergy.", "tier": "medicine_safety"},
                field="medicines_allergies")]
        if fields:
            field = fields[0]
            what, why = _FIELD_REASONS.get(field, (field.replace("_", " "), "This may change medicine safety."))
            return [_profile_question(field, "medicine_safety", why)]

    protocol = outlook.get("approved_protocol")
    if not protocol:
        return []
    missing = prescription_engine.missing_requirements(state, record, protocol)
    if "pregnancy" in missing and "breastfeeding" in missing:
        missing = [field for field in missing if field != "breastfeeding"]
        missing[missing.index("pregnancy")] = "pregnancy_breastfeeding"
    for field in missing:
        if field == "onset":
            continue
        if f"profile:{field}" in asked or patient_profile.declined(profile, field):
            continue
        if field not in _FIELD_QUESTIONS and field not in ("pregnancy_breastfeeding",):
            continue
        _what, why = _FIELD_REASONS.get(field, (field.replace("_", " "), "The approved protocol requires this detail."))
        return [_profile_question(field, f"protocol:{protocol['id']}",
                                 f"Required by the approved protocol. {why}")]
    return []


def question_candidates(state: dict, record: dict, outlook_fn) -> list[dict]:
    """Return only required safety and medicine checks; optional questions are AI-generated."""
    housekeeping = symptom_tracker.next_question(record)
    if housekeeping and housekeeping["kind"] == "past_check":
        housekeeping["required"] = True
        return [housekeeping]
    if not _present(record) or warning_signs.active_emergency(state):
        return []

    asked = set(record.get("asked") or [])
    candidates = _warning_candidates(state, record, asked)
    if candidates:
        return candidates

    missing_onset = [key for key in _present(record)
                     if not record["symptoms"][key].get("onset") and f"onset:{key}" not in asked]
    quick = bool(state.get("wants_medicine"))      # the patient is waiting for a medicine: one question, not two
    if missing_onset and quick:
        candidates = _treatment_candidate(state, record, asked, outlook_fn())
        if candidates and candidates[0]["id"] == "profile:medicines_allergies":
            subject = symptom_tracker.label(record, missing_onset[0])
            candidates[0]["text"] = (f"When did your {subject} start, have you taken any medicine for it yet, and do you "
                                     "have any allergies to medicines?")
        return candidates
    if missing_onset:
        names = [symptom_tracker.label(record, key) for key in missing_onset]
        subject = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return [_question(
            "onset:" + "+".join(missing_onset), "onset",
            f"When did your {subject} start?",
            {"addresses": "symptom duration", "affects": ["safety", "assessment"],
             "why": "Duration can change which care guidance applies.", "tier": "safety"},
            symptoms=missing_onset)]

    return _treatment_candidate(state, record, asked, outlook_fn())


def next_question(state: dict, record: dict, outlook_fn) -> dict | None:
    candidates = question_candidates(state, record, outlook_fn)
    return candidates[0] if candidates else None


def log(state: dict, question: dict | None) -> None:
    if not question:
        return
    entries = state.setdefault("qlog", [])
    tier = (question.get("reason") or {}).get("tier", "")
    if not any(entry[0] == question["id"] for entry in entries):
        entries.append([question["id"], tier])
        del entries[:-30]
