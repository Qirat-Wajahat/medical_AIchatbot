"""Prescription eligibility, safety checks and draft preparation.

Pipeline (every step is deterministic; no language model is involved):

    consultation state + symptom record + assessment
      -> patient-level gates   emergency, condition, contradictions, protocol found,
                               protocol approved by a verified clinician (exact
                               content hash), protocol current, medicine indicated,
                               age / minor, required patient information, population
      -> medicine-level checks per protocol option: medicine record exists,
                               formulation consistent with the record, every required
                               prescription field present, patient-specific safety
                               (allergy, duplicate ingredient, interactions,
                               conditions, pregnancy, condition-specific cautions)
      -> evidence              retrieved passages that support the decision
      -> draft                 fields copied VERBATIM from the approved protocol

A draft is never an authorized prescription. It is stored as
"pending_review" and becomes authorized only when an authenticated clinician
approves it (services/rx_store.py, clinician portal).
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from services import clinical_knowledge as ck
from services import patient_profile
from services import retrieval
from services import symptom_tracker

PENDING_LABEL = "PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION"
DIAGNOSIS_STATUS_POSSIBLE = "Possible condition (AI-generated assessment, not confirmed by a clinician)"

TEXT = {
    "EMERGENCY": "You reported a warning sign that needs urgent medical care, so no prescription can be "
                 "prepared. Please get urgent medical care now.",
    "NO_SYMPTOMS": "No current symptoms are recorded, so there is nothing to prescribe for.",
    "NO_CONDITION": "Your symptoms don't match any condition in my clinical rules, so there is no treatment "
                    "protocol to apply. Please see a doctor, who can examine you.",
    "NO_PROTOCOL": "There is no treatment protocol in my knowledge base for this combination of symptoms, so I "
                   "can't suggest specific treatment. Please see a doctor, who can examine you.",
    "CONFLICTING_CONDITIONS": "Your symptoms fit more than one possible condition with different treatments, "
                              "so a clinician needs to assess you before any prescription.",
    "CONTRADICTORY_ANSWERS": "Some of your answers contradict each other. A clinician needs to clarify them "
                             "with you before a prescription can be prepared.",
    "PROTOCOL_NOT_APPROVED": "No qualified clinician has authorized a treatment protocol for this situation, "
                             "so I can't give a dose, frequency, timing or duration. A doctor or pharmacist "
                             "needs to decide these for you.",
    "PROTOCOL_OUTDATED": "The treatment protocol for this situation is past its review date, so it can't be "
                         "used until a clinician reviews it again.",
    "DB_UNAVAILABLE": "The prescription service is unavailable right now, so I can't check for an approved "
                      "treatment protocol. Your consultation is saved in this conversation.",
    "NOT_INDICATED": "Medicine is not part of the recommended treatment for this situation; the self-care "
                     "advice is the recommended management.",
    "MINOR": "You are under 18, so medicine decisions must be made with a parent or guardian and a doctor or "
             "pharmacist.",
    "AGE_UNKNOWN": "Your age is not known.",
    "NAME_MISSING": "Your name, or another way to identify you, is needed for a prescription draft.",
    "ALLERGIES_UNKNOWN": "Your allergies are not confirmed.",
    "REGULAR_MEDS_UNKNOWN": "Your regular medicines are not confirmed.",
    "ILLNESS_MEDS_UNKNOWN": "Your medicines already taken are not confirmed.",
    "CONDITIONS_UNKNOWN": "Your long-term medical conditions are not confirmed.",
    "PREGNANCY_UNKNOWN": "Whether you are pregnant or breastfeeding is not confirmed.",
    "WEIGHT_REQUIRED": "Your weight is needed for this protocol and is not known.",
    "POPULATION_AGE": "This protocol does not cover your age group.",
    "POPULATION_PREGNANCY": "This protocol does not cover pregnancy or breastfeeding.",
    "SEE_DOCTOR_FIRST": "Your answers mean a doctor should see you first.",
    "NO_SUITABLE_MEDICINE": "None of the protocol's medicines is suitable for you without a clinician's review.",
}


def _blocker(code: str, detail: str | None = None) -> dict:
    text = TEXT[code] + (f" ({detail})" if detail else "")
    return {"code": code, "text": text}


def _present(record: dict) -> list[str]:
    return [k for k, e in record["symptoms"].items() if e.get("status") == "present"]


def emergency_reasons(state: dict, record: dict, signals=()) -> list[str]:
    """Warning signs reported anywhere in the consultation."""
    reasons = [str(s) for s in signals or []]
    for key, entry in record["symptoms"].items():
        if entry.get("warning") == "yes":
            reasons.append(f"warning sign reported with {entry.get('label', key)}")
    for spec in ck.rules().get("focused_questions") or []:
        answer = (state.get("findings", {}).get(spec["id"]) or {}).get("answer")
        if spec.get("type") == "red_flag" and answer and answer == spec.get("urgent_on"):
            reasons.append(f"red flag: {spec['id']}")
    return list(dict.fromkeys(reasons))


def _formulation_consistent(option_formulation: str, record_formulations: list[str]) -> bool:
    def words(text):
        return {w.rstrip("s") for w in str(text).lower().replace("/", " ").split() if len(w) > 2}
    wanted = words(option_formulation)
    return any(wanted & words(listed) for listed in record_formulations or [])


def _protocol_current(protocol: dict, today: date | None = None) -> bool:
    review_due = protocol.get("review_due")
    if not review_due:
        return True
    try:
        return date.fromisoformat(str(review_due)) >= (today or date.today())
    except ValueError:
        return False


def evaluate(state: dict, record: dict, assessment: dict, emergency_signals=(), today: date | None = None) -> dict:
    """Decide whether a prescription draft can be prepared, and prepare its lines."""
    profile = state["profile"]
    decision = {"eligible": False, "blockers": [], "protocol": None, "items": [], "excluded": [],
                "evidence": [], "condition": {"ids": [], "labels": [], "status": DIAGNOSIS_STATUS_POSSIBLE}}
    blockers = decision["blockers"]
    pattern_ids = [p["id"] for p in assessment.get("patterns") or []]
    decision["condition"]["ids"] = pattern_ids
    decision["condition"]["labels"] = [p["label"] for p in assessment.get("patterns") or []]

    emergency = emergency_reasons(state, record, emergency_signals)
    if emergency:
        blockers.append(_blocker("EMERGENCY"))
        return decision
    if not _present(record):
        blockers.append(_blocker("NO_SYMPTOMS"))
        return decision
    if not pattern_ids:
        blockers.append(_blocker("NO_CONDITION"))
        return decision

    candidates = []
    for pattern_id in pattern_ids:
        found = ck.protocol_for([pattern_id])
        if found and found["id"] not in [c["id"] for c in candidates]:
            candidates.append(found)
    if not candidates:
        blockers.append(_blocker("NO_PROTOCOL"))
        return decision
    if len(candidates) > 1:
        blockers.append(_blocker("CONFLICTING_CONDITIONS", ", ".join(c["title"] for c in candidates)))
        return decision
    protocol = candidates[0]
    content_hash = ck.protocol_hash(protocol)
    decision["protocol"] = {"id": protocol["id"], "title": protocol["title"], "hash": content_hash,
                            "review_due": protocol.get("review_due"), "approval": None}

    try:
        approval = ck.protocol_approval(protocol)
    except Exception:  # noqa: BLE001 - any database failure blocks safely
        blockers.append(_blocker("DB_UNAVAILABLE"))
        return decision
    if approval is None:
        blockers.append(_blocker("PROTOCOL_NOT_APPROVED"))
    else:
        decision["protocol"]["approval"] = {
            "clinician": approval["full_name"], "council": approval["registration_council"],
            "registration": approval["registration_number"], "approved_at": approval["approved_at"]}
    if not _protocol_current(protocol, today):
        blockers.append(_blocker("PROTOCOL_OUTDATED", f"review was due {protocol.get('review_due')}"))
    options = protocol.get("medicine_options") or []
    if not options:
        blockers.append(_blocker("NOT_INDICATED"))

    contradictions = [c for c in state.get("contradictions") or [] if not c.get("resolved")]
    if contradictions:
        blockers.append(_blocker("CONTRADICTORY_ANSWERS", "; ".join(c["text"] for c in contradictions)))

    eligibility = protocol.get("eligibility") or {}
    age = profile.get("age")
    if patient_profile.is_minor(profile):
        blockers.append(_blocker("MINOR"))
    elif age is None:
        blockers.append(_blocker("AGE_UNKNOWN"))
    else:
        low, high = eligibility.get("min_age_years"), eligibility.get("max_age_years")
        if (low is not None and age < low) or (high is not None and age > high):
            blockers.append(_blocker("POPULATION_AGE"))
    if not profile.get("name"):
        blockers.append(_blocker("NAME_MISSING"))
    for field, code in (("allergies", "ALLERGIES_UNKNOWN"), ("regular_medicines", "REGULAR_MEDS_UNKNOWN"),
                        ("illness_medicines", "ILLNESS_MEDS_UNKNOWN"), ("conditions", "CONDITIONS_UNKNOWN")):
        if profile[field]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE):
            blockers.append(_blocker(code))
    if eligibility.get("exclude_pregnancy"):
        could_be_pregnant = profile.get("sex") != "male" and (age is None or 12 <= age <= 55)
        if profile.get("pregnancy") in ("pregnant", "breastfeeding"):
            blockers.append(_blocker("POPULATION_PREGNANCY"))
        elif could_be_pregnant and profile.get("pregnancy") is None:
            blockers.append(_blocker("PREGNANCY_UNKNOWN"))
    if eligibility.get("requires_weight") and profile.get("weight_kg") is None:
        blockers.append(_blocker("WEIGHT_REQUIRED"))
    if assessment.get("see_doctor_today"):
        blockers.append(_blocker("SEE_DOCTOR_FIRST", "; ".join(assessment["see_doctor_today"])))

    if blockers:
        return decision

    for option in options:
        key = option.get("ingredient")
        spec = ck.ingredient(key) if key else {}
        reasons = []
        if not spec:
            reasons.append({"code": "MEDICINE_UNVERIFIED",
                            "text": f"'{key}' has no verified medicine record, so it cannot be prescribed."})
        else:
            missing = ck.missing_rx_fields(option)
            if missing:
                reasons.append({"code": "DOSE_INCOMPLETE",
                                "text": "The protocol does not specify: " + ", ".join(missing) + "."})
            if option.get("formulation") and not _formulation_consistent(option["formulation"],
                                                                         spec.get("formulations")):
                reasons.append({"code": "FORMULATION_CONFLICT",
                                "text": f"The protocol's formulation '{option['formulation']}' does not match the "
                                        f"medicine record ({', '.join(spec.get('formulations') or [])})."})
            review = ck.check_ingredient(key, profile, pattern_ids)
            if review["status"] != "option":
                reasons.append({"code": f"SAFETY_{review['status'].upper()}", "text": " ".join(review["notes"])})
        name = ck.generic_name(key) if spec else str(key)
        if reasons:
            decision["excluded"].append({"ingredient": key, "medicine": name, "reasons": reasons})
            continue
        item = {
            "ingredient": key,
            "medicine": name,
            "brand": option.get("brand") or None,
            "purpose": option.get("purpose", ""),
            "precautions": list(spec.get("warnings") or [])[:2],
            "medicine_record_status": (ck.medicines().get("meta") or {}).get("review_status", ""),
            "sources": list(spec.get("sources") or []),
        }
        for field in ck.DOSING_FIELDS:
            value = option.get(field)
            item[field] = value if (value is not None and str(value).strip()) else None
        decision["items"].append(item)

    if not decision["items"]:
        blockers.append(_blocker("NO_SUITABLE_MEDICINE"))
        return decision

    labels = [symptom_tracker.label(record, k) for k in _present(record)]
    decision["evidence"] = [
        {"id": p["id"], "kind": p["kind"], "title": p["title"], "sources": p["sources"],
         "review_status": p["review_status"], "matched": p.get("matched", False)}
        for p in retrieval.evidence_for(labels, pattern_ids, protocol["id"],
                                        [i["ingredient"] for i in decision["items"]])]
    decision["eligible"] = True
    return decision


def build_draft(state: dict, record: dict, assessment: dict, plan: dict, decision: dict) -> dict:
    """The structured draft document stored for clinician review. Values are copied, never generated."""
    if not decision.get("eligible"):
        raise ValueError("not eligible")
    profile = state["profile"]
    protocol = ck.protocols()
    protocol = next(p for p in protocol.get("protocols") or [] if p["id"] == decision["protocol"]["id"])
    return {
        "status_label": PENDING_LABEL,
        "prepared_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "patient": {
            "name": profile.get("name"),
            "name_status": "Patient-reported; identity not verified",
            "age": profile.get("age"),
            "sex": profile.get("sex"),
            "weight_kg": profile.get("weight_kg"),
            "pregnancy": profile.get("pregnancy"),
            "allergies": patient_profile.describe_list(profile, "allergies"),
            "conditions": patient_profile.describe_list(profile, "conditions"),
            "regular_medicines": patient_profile.describe_list(profile, "regular_medicines"),
            "illness_medicines": patient_profile.describe_list(profile, "illness_medicines"),
        },
        "clinical": {
            "complaint": assessment.get("symptom_lines") or [],
            "findings": assessment.get("findings") or [],
            "assessment": decision["condition"]["labels"],
            "diagnosis_status": decision["condition"]["status"],
        },
        "protocol": decision["protocol"],
        "items": decision["items"],
        "excluded": decision["excluded"],
        "non_medicine_management": list(plan.get("supportive_care") or protocol.get("supportive_care") or []),
        "not_recommended": list(protocol.get("not_recommended") or []),
        "follow_up": list(protocol.get("follow_up") or []),
        "warning_signs": list(assessment.get("warning_signs") or []),
        "sources": list(protocol.get("sources") or []),
        "evidence": decision["evidence"],
        "knowledge_review_status": {
            "rules": (ck.rules().get("meta") or {}).get("review_status", ""),
            "medicines": (ck.medicines().get("meta") or {}).get("review_status", ""),
        },
    }


def missing_required_fields(draft: dict) -> list[str]:
    """Fields that must be present before a draft can be finalized."""
    missing = []
    patient = draft.get("patient") or {}
    if not patient.get("name"):
        missing.append("patient name")
    if patient.get("age") is None:
        missing.append("patient age")
    items = draft.get("items") or []
    if not items:
        missing.append("medicine lines")
    for item in items:
        for field in ck.REQUIRED_RX_FIELDS:
            if not str(item.get(field) or "").strip():
                missing.append(f"{item.get('medicine', '?')}: {field}")
    if not (draft.get("protocol") or {}).get("approval"):
        missing.append("protocol approval")
    return missing
