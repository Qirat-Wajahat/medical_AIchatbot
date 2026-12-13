"""Adaptive question selection for the consultation.

There is no fixed questionnaire. Each complaint has its own pathway in
``data/clinical/clinical_rules.json`` (sore throat, headache, rash, stomach
pain, ...). Every candidate question carries:

    addresses   the clinical uncertainty it resolves
    affects     the decisions its answer can change: assessment, safety, treatment
    why         a short clinical reason

A candidate is asked only when ALL of these hold:
  1. it has not been asked, and the patient has not already given the answer
     (volunteered facts count; unknown is never treated as "no");
  2. its condition applies to the current symptoms (e.g. temperature only with a fever);
  3. its answer could still change a decision now — for treatment questions that
     means medicine information will actually be shown, or an approved
     prescription protocol actually requires the field.

Selection order (one question per turn):
  0. symptom-record housekeeping (is a past symptom still present?)
  1. warning-sign clarifications, then warning signs of every active complaint
     (emergency-level signs can share one screening question only when none of
     them is easily confused with a benign feature)
  2. the primary complaint's pathway; secondary complaints add their onset and
     the questions marked ``secondary``
  3. medicine-safety questions, only when medicine information will be shown
  4. a protocol's required information, only when an approved protocol applies

When nothing qualifies, the consultation has enough for the next safe step and
the assessment is given. Each asked question is logged with its reason in
``state["qlog"]``.
"""

from __future__ import annotations

from services import clinical_knowledge as ck
from services import patient_profile
from services import prescription_engine
from services import symptom_tracker
from services import warning_signs

_SCREEN_LIMIT = 4

_FIELD_QUESTIONS = {
    "medicines_allergies": "Have you taken any medicine for this yet, and do you have any allergies to medicines?",
    "illness_medicines": "Have you taken any medicine for these symptoms so far, and if so, which one and when?",
    "allergies": "Do you have any allergies to medicines or anything else?",
    "age": "How old are you?",
    "regular_medicines": "Do you take any medicines regularly, including supplements?",
    "conditions": "Do you have any long-term medical conditions, such as diabetes, high blood pressure, asthma, "
                  "or kidney, liver, heart or stomach problems?",
    "pregnancy_breastfeeding": "Are you pregnant or breastfeeding, or could you be pregnant?",
    "pregnancy": "Are you pregnant, or is there any chance you could be?",
    "breastfeeding": "Are you breastfeeding?",
    "weight": "What is your weight?",
    "name": "May I have your full name? It is needed only for the prescription draft that a clinician will review.",
}
_FIELD_REASONS = {
    "illness_medicines": ("medicines already taken", "Avoids a double dose of the same ingredient."),
    "allergies": ("allergies", "Rules out any medicine you are allergic to."),
    "age": ("age", "The protocol applies only to an age range."),
    "regular_medicines": ("regular medicines", "Checks for interactions with the protocol's medicines."),
    "conditions": ("long-term conditions", "Some conditions make the protocol's medicines unsafe."),
    "pregnancy": ("pregnancy", "Some of the protocol's medicines are not suitable in pregnancy."),
    "breastfeeding": ("breastfeeding", "The protocol excludes breastfeeding."),
    "weight": ("weight", "The protocol's doses depend on weight."),
    "onset": ("when the symptoms started", "The protocol requires the duration."),
    "name": ("your name", "A prescription draft must identify the patient."),
}


# ---------------------------------------------------------------- pathways

def pathways() -> dict:
    return ck.rules().get("pathways") or {}


def pathway_of(symptom_key: str) -> str | None:
    for pid, spec in pathways().items():
        if symptom_key in (spec.get("symptoms") or []):
            return pid
    return None


def _present(record: dict) -> list[str]:
    return [k for k in symptom_tracker.active_symptoms(record) if record["symptoms"][k]["status"] == "present"]


def active_pathways(record: dict) -> list[tuple[str, list[str]]]:
    """[(pathway_id, [symptom keys])] in the order the patient reported the complaints."""
    order: list[str] = []
    members: dict[str, list[str]] = {}
    for key in _present(record):
        pid = pathway_of(key) or "default"
        if pid not in members:
            order.append(pid)
            members[pid] = []
        members[pid].append(key)
    # A complaint with its own pathway leads over one handled by the generic pathway.
    order = sorted(order, key=lambda pid: (pid == "default", order.index(pid)))
    return [(pid, members[pid]) for pid in order]


def _applies(spec: dict, present: set[str]) -> bool:
    if spec.get("when_all") and not set(spec["when_all"]) <= present:
        return False
    if spec.get("when_any") and not set(spec["when_any"]) & present:
        return False
    if spec.get("when_none") and set(spec["when_none"]) & present:
        return False
    return True


def _main_onset_days(record: dict, keys) -> int | None:
    from services import consultation          # local import: consultation imports this module
    days = [consultation.onset_days(record["symptoms"][k].get("onset")) for k in keys if k in record["symptoms"]]
    days = [d for d in days if d is not None]
    return max(days) if days else None


def _condition_holds(spec: dict, present: set[str], record: dict, keys) -> bool:
    """when_all / when_any / when_none on symptoms, plus min_onset_days on the complaint's duration."""
    if not _applies(spec, present):
        return False
    if spec.get("min_onset_days") is not None:
        days = _main_onset_days(record, keys)
        if days is None or days < spec["min_onset_days"]:
            return False
    return True


def _started_recently(entry: dict) -> bool:
    from services import consultation
    days = consultation.onset_days(entry.get("onset"))
    return days is not None and days <= 1


def _pattern_ids(present: set[str]) -> frozenset:
    out = set()
    for pattern in ck.rules().get("patterns") or []:
        if pattern.get("requires_all") and not set(pattern["requires_all"]) <= present:
            continue
        if any(not set(group) & present for group in pattern.get("requires_any") or []):
            continue
        if pattern.get("excludes_any") and set(pattern["excludes_any"]) & present:
            continue
        out.add(pattern.get("id"))
    return frozenset(out)


def _could_change_assessment(features, present: set[str]) -> bool:
    """Value-of-information check: would learning that any of these features is present
    change which possible explanations apply? If not, the question is not asked."""
    base = _pattern_ids(present)
    return any(_pattern_ids(present | {feature}) != base for feature in features)


def question_budget() -> int:
    return int((ck.rules().get("question_policy") or {}).get("optional_budget", 3))


def optional_asked(state: dict) -> int:
    """Optional (assessment) questions already asked in this consultation."""
    return sum(1 for _qid, tier in state.get("qlog") or [] if tier == "assessment")


# ---------------------------------------------------------------- candidates

def _q(qid: str, kind: str, text: str, reason: dict, **extra) -> dict:
    # "required" means no selector (Groq included) may skip it: warning-sign checks and
    # their clarifications, medicine-safety facts before medicine information is shown,
    # an approved protocol's requirements, and pregnancy where a pathway needs it.
    # Ordinary pathway questions are optional: they are asked only while they can still
    # change the assessment and the question budget allows.
    tier = reason.get("tier") or ""
    required = (tier in ("safety", "medicine_safety") or tier.startswith("protocol:")
                or kind in ("warning", "warning_followup", "past_check")
                or (kind == "profile" and extra.get("field") == "pregnancy"))
    question = {"id": qid, "kind": kind, "symptoms": [], "text": text, "reason": reason,
                "required": required}
    question.update(extra)
    return question


def _reason(spec: dict, tier: str) -> dict:
    return {"addresses": spec.get("addresses", ""), "affects": list(spec.get("affects") or []),
            "why": spec.get("why", ""), "tier": tier}


def _warning_candidates(state: dict, record: dict, asked: set[str]) -> list[dict]:
    present = set(_present(record))
    out: list[dict] = []

    # Clarifications come first: an ambiguous answer about a warning sign is resolved
    # before anything else is asked.
    for cid in warning_signs.unclear(state):
        if warning_signs.clarification_count(state, cid) == 0:
            out.append(_q(f"clarify:{cid}", "warning", warning_signs.clarify_text(cid),
                          {"addresses": f"whether you have {warning_signs.short(cid)}", "affects": ["safety"],
                           "why": "Your answer could mean a harmless symptom or a warning sign.", "tier": "safety"},
                          concepts=[cid], clarify=True))
    if out:
        return out[:1]

    pending: list[str] = []
    for pid, _keys in active_pathways(record):
        spec = pathways().get(pid) or {}
        conditions = spec.get("warning_conditions") or {}
        for cid in spec.get("warning_signs") or []:
            if cid in (spec.get("detect_only") or []):
                continue
            if cid in conditions and not _condition_holds(conditions[cid], present, record, _keys):
                continue
            if warning_signs.status(state, cid) is not None or f"warning:{cid}" in asked:
                continue
            if cid not in pending:
                pending.append(cid)
    if not pending:
        return []
    first = pending[0]
    spec = warning_signs.concept(first)
    if not spec.get("screenable", True):
        group = [first]
    else:
        # One screening question covers every screenable sign still unchecked, emergency
        # signs first; a bare "yes" is then handled as the most urgent of them.
        group = [c for c in pending if warning_signs.concept(c).get("screenable", True)]
        group.sort(key=lambda c: 0 if warning_signs.urgency(c) == warning_signs.EMERGENCY else 1)
        group = group[:_SCREEN_LIMIT]
    reason = {"addresses": "warning signs: " + ", ".join(warning_signs.short(c) for c in group),
              "affects": ["safety"], "why": "A warning sign changes the advice to urgent care.", "tier": "safety"}
    return [_q("warning:" + "+".join(group), "warning", warning_signs.question_for(group), reason,
               concepts=group)]


def _known_feature(record: dict, key: str) -> bool:
    entry = record["symptoms"].get(key)
    return bool(entry) and entry.get("status") in ("present", "denied", "resolved", "past")


def mark_unreported_features_denied(record: dict) -> None:
    """Apply a clear "no other symptoms" reply to the active pathways' feature screens."""
    for pid, _keys in active_pathways(record):
        spec = pathways().get(pid) or {}
        for question in spec.get("questions") or []:
            if question.get("type") == "features":
                features = question.get("features") or []
            elif question.get("type") == "symptom":
                features = [question.get("symptom")]
            else:
                continue
            for feature in features:
                if feature and feature not in record["symptoms"]:
                    symptom_tracker.add_symptom(record, feature, "denied")


def _pathway_candidates(state: dict, record: dict, asked: set[str]) -> list[dict]:
    present_list = _present(record)
    present = set(present_list)
    symptoms = record["symptoms"]
    profile = state["profile"]
    findings = state.get("findings") or {}
    out: list[dict] = []
    for index, (pid, keys) in enumerate(active_pathways(record)):
        spec = pathways().get(pid) or {}
        primary = index == 0
        main = keys[0]
        for qspec in spec.get("questions") or []:
            qtype = qspec["type"]
            if not primary and qtype != "onset" and not qspec.get("secondary"):
                continue
            if not _applies(qspec, present):
                continue
            reason = _reason(qspec, "assessment")
            if not _condition_holds(qspec, present, record, keys):
                continue
            if qtype == "onset":
                missing = [k for k in keys if not symptoms[k].get("onset") and f"onset:{k}" not in asked]
                if missing:
                    names = symptom_tracker._names(record, missing)
                    text = f"When did your {names} start?" if len(missing) == 1 else f"When did the {names} start?"
                    # How long it has lasted drives the duration rules (for example "fever for more than
                    # three days: see a doctor"), so it is a safety fact, not an optional question.
                    out.append(_q("onset:" + "+".join(missing), "onset", text, _reason(qspec, "safety"),
                                  symptoms=missing))
            elif qtype in ("progression", "severity"):
                if qtype == "progression" and _started_recently(symptoms[main]):
                    continue        # a symptom that began today or last night has no course to report yet
                if symptoms[main].get(qtype) is None and f"{qtype}:{main}" not in asked:
                    name = symptom_tracker.label(record, main)
                    if qtype == "progression":
                        text = (f"{symptom_tracker._is_are_cap(record, main)} your {name} getting better, staying "
                                "the same, or getting worse?")
                    else:
                        text = f"How would you describe your {name} — mild, moderate or severe?"
                    out.append(_q(f"{qtype}:{main}", qtype, text, reason, symptoms=[main]))
            elif qtype == "features":
                unknown = [f for f in qspec["features"] if not _known_feature(record, f)]
                qid = f"features:{qspec['id']}"
                if unknown and qid not in asked and _could_change_assessment(unknown, present):
                    out.append(_q(qid, "features", qspec["text"], reason, features=qspec["features"]))
            elif qtype == "symptom":
                qid = f"focus:{qspec['id']}"
                if not _known_feature(record, qspec["symptom"]) and qid not in asked \
                        and _could_change_assessment([qspec["symptom"]], present):
                    out.append(_q(qid, "features", qspec["text"], reason, features=[qspec["symptom"]]))
            elif qtype == "finding":
                qid = f"finding:{qspec['id']}"
                if qspec["id"] not in findings and qid not in asked:
                    out.append(_q(qid, "finding", qspec["text"], reason, finding=qspec["id"],
                                  free_text=bool(qspec.get("free_text"))))
            elif qtype == "temperature":
                if "temperature" not in findings and "focus:temperature" not in asked:
                    out.append(_q("focus:temperature", "finding",
                                  "Have you measured your temperature, and if so, what was the highest reading?",
                                  reason, finding="temperature"))
            elif qtype == "other_symptoms":
                # Someone who has already described several symptoms has told us the picture.
                if "other_symptoms" not in asked and len(present) < 2:
                    out.append(_q("other_symptoms", "other_symptoms", "Have you noticed any other symptoms?", reason))
            elif qtype == "pregnancy":
                if _pregnancy_question_relevant(profile) and "profile:pregnancy" not in asked:
                    out.append(_q("profile:pregnancy", "profile", "Is there any chance you could be pregnant? "
                                  "I ask because it changes which causes and treatments need to be considered.",
                                  reason, field="pregnancy"))
    return out


def _pregnancy_question_relevant(profile: dict) -> bool:
    """Only when pregnancy is still possible and not yet answered (never from age or name)."""
    return not patient_profile.pregnancy_known(profile) and profile.get("pregnancy") != "not_sure" \
        and not patient_profile.declined(profile, "pregnancy")


def _field_question(field: str, reason: dict) -> dict:
    return _q(f"profile:{field}", "profile", _FIELD_QUESTIONS[field], reason, field=field)


def _treatment_candidates(state: dict, record: dict, asked: set[str], outlook: dict) -> list[dict]:
    profile = state["profile"]
    out: list[dict] = []

    # Medicine information will be shown: ask what changes it most.
    if outlook.get("medicine_information"):
        fields = [field for field in ck.rules().get("general_medicine_safety_fields") or []
                  if profile[field]["status"] == patient_profile.UNKNOWN and f"profile:{field}" not in asked]
        if set(fields) >= {"illness_medicines", "allergies"} and "profile:medicines_allergies" not in asked:
            # Two closely related safety facts, asked together.
            out.append(_field_question("medicines_allergies", {
                "addresses": "medicines already taken and allergies", "affects": ["treatment"],
                "why": "Avoids a double dose and rules out any medicine you are allergic to.",
                "tier": "medicine_safety"}))
            return out
        for field in fields:
            what, why = _FIELD_REASONS[field]
            out.append(_field_question(field, {"addresses": what, "affects": ["treatment"], "why": why,
                                               "tier": "medicine_safety"}))
    if out:
        return out

    protocol = outlook.get("approved_protocol")
    if not protocol:
        return []
    missing = prescription_engine.missing_requirements(state, record, protocol)
    tier = f"protocol:{protocol['id']}"
    if "pregnancy" in missing and "breastfeeding" in missing:
        missing = [f for f in missing if f != "breastfeeding"]
        missing[missing.index("pregnancy")] = "pregnancy_breastfeeding"
    for field in missing:
        if field == "onset":
            continue            # asked by the pathway; never re-asked here
        base = "pregnancy" if field == "pregnancy_breastfeeding" else field
        if f"profile:{field}" in asked or patient_profile.declined(profile, base):
            continue
        if base == "age" and profile.get("age_conflict"):
            continue            # the conflict question is already pending
        if base == "name" and profile.get("name_declined"):
            continue
        if base == "allergies" and profile["allergies"]["status"] == patient_profile.NOT_SURE:
            continue            # the patient told us they don't know; asking again won't help
        if base in ("regular_medicines", "illness_medicines", "conditions") and \
                profile[base]["status"] == patient_profile.NOT_SURE:
            continue
        if base == "pregnancy" and profile.get("pregnancy") == "not_sure":
            continue
        what, why = _FIELD_REASONS[base]
        out.append(_field_question(field, {"addresses": what, "affects": ["treatment"],
                                           "why": f"Required by the approved protocol '{protocol['title']}'. {why}",
                                           "tier": tier}))
        break
    return out


# ---------------------------------------------------------------- selection

def question_candidates(state: dict, record: dict, outlook_fn) -> list[dict]:
    """Return eligible questions, keeping safety and medicine-safety questions mandatory.

    ``outlook_fn()`` returns {"medicine_information": bool, "approved_protocol": dict | None};
    it is evaluated lazily because it needs an assessment.
    """
    housekeeping = symptom_tracker.next_question(record)
    if housekeeping and housekeeping["kind"] in ("past_check", "other_symptoms") and \
            not _present(record):
        housekeeping["required"] = True
        return [housekeeping]
    if housekeeping and housekeeping["kind"] == "past_check":
        housekeeping["required"] = True
        return [housekeeping]
    if not _present(record):
        return []
    if warning_signs.active_emergency(state):
        return []               # urgent care first: no routine questions
    asked = set(record.get("asked") or [])
    candidates = _warning_candidates(state, record, asked)
    if candidates:
        return candidates
    candidates = _pathway_candidates(state, record, asked)
    required = [candidate for candidate in candidates if candidate.get("required")]
    if required:
        return required
    if candidates and optional_asked(state) < question_budget():
        # Optional questions whose answer bears on safety (course, severity, temperature) first.
        return sorted(candidates, key=lambda c: "safety" not in (c.get("reason") or {}).get("affects", []))
    # Over budget: only finish a question the patient answered in part ("no cough" to
    # "fever, cough, runny nose or swollen glands"); start no new optional one.
    logged = {qid for qid, _tier in state.get("qlog") or []}
    reopened = [c for c in candidates if c["id"] in logged]
    if reopened:
        return reopened[:1]
    outlook = outlook_fn()
    candidates = _treatment_candidates(state, record, asked, outlook)
    return candidates


def next_question(state: dict, record: dict, outlook_fn) -> dict | None:
    """Return the deterministic first choice for callers that need one question."""
    candidates = question_candidates(state, record, outlook_fn)
    return candidates[0] if candidates else None


def log(state: dict, question: dict | None) -> None:
    """Remember why each question was asked (compact: id and tier)."""
    if not question:
        return
    entries = state.setdefault("qlog", [])
    tier = (question.get("reason") or {}).get("tier", "")
    if not any(entry[0] == question["id"] for entry in entries):
        entries.append([question["id"], tier])
        del entries[:-30]


def reason_for(question: dict) -> dict:
    return question.get("reason") or {}
