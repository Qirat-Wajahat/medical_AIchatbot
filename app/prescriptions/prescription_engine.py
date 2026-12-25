"""Prescription eligibility, safety checks and draft preparation.

Pipeline (every step is deterministic; no language model is involved):

    consultation state + symptom record + assessment
      -> patient-level gates   active or unclear warning sign, condition, protocol
                               found, protocol approved by a verified clinician (exact
                               content hash), protocol current, medicine indicated,
                               contradictions, population (age, pregnancy), and only
                               the patient information the protocol's requirements
                               block lists (see requirements())
      -> medicine-level checks per protocol option: medicine record exists,
                               formulation consistent with the record, every required
                               prescription field present, patient-specific safety
                               (allergy, duplicate ingredient, interactions,
                               conditions, pregnancy, condition-specific cautions)
      -> evidence              retrieved passages that support the decision
      -> draft                 fields copied VERBATIM from the approved protocol

A draft is never an authorized prescription. It is stored as
"pending_review" and becomes authorized only when an authenticated clinician
approves it (app/prescriptions/rx_store.py, clinician portal).
"""

from __future__ import annotations

from datetime import date, datetime, timezone

from app.clinical import clinical_knowledge as ck
from app.conversation import patient_profile
from app.clinical import retrieval
from app.conversation import symptom_tracker

PENDING_LABEL = "PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION"
DIAGNOSIS_STATUS_POSSIBLE = "Possible condition (AI-generated assessment, not confirmed by a clinician)"

TEXT = {
    "EMERGENCY": "You reported a warning sign that needs urgent medical care, so no prescription can be "
                 "prepared. Please get urgent medical care now.",
    "WARNING_SIGN_UNCLEAR": "A possible warning sign could not be confirmed or ruled out, so a clinician needs to "
                            "assess you before any prescription.",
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
                             "so I can't give you a personal dose, frequency, timing or duration. A doctor or pharmacist "
                             "needs to decide these for you.",
    "PROTOCOL_OUTDATED": "The treatment protocol for this situation is past its review date, so it can't be "
                         "used until a clinician reviews it again.",
    "DB_UNAVAILABLE": "The prescription service is unavailable right now, so I can't check for an approved "
                      "treatment protocol. Your consultation is saved in this conversation.",
    "NOT_INDICATED": "Medicine is not part of the recommended treatment for this situation; the self-care "
                     "advice is the recommended management.",
    "MINOR": "You are under 18, so medicine decisions must be made with a parent or guardian and a doctor or "
             "pharmacist.",
    "AGE_UNKNOWN": "Your age is not known. The protocol applies only to an age range, so it can't be checked.",
    "NAME_MISSING": "Your name, or another way to identify you, is needed for a prescription draft.",
    "ALLERGIES_UNKNOWN": "Your allergies are not confirmed. Every medicine in the protocol must be checked "
                         "against your allergies first.",
    "REGULAR_MEDS_UNKNOWN": "Your regular medicines are not confirmed. They are needed to check for "
                            "interactions with the protocol's medicines.",
    "ILLNESS_MEDS_UNKNOWN": "Your medicines already taken are not confirmed. They are needed to avoid a "
                            "double dose of the same ingredient.",
    "CONDITIONS_UNKNOWN": "Your long-term medical conditions are not confirmed. Some conditions make the "
                          "protocol's medicines unsafe.",
    "PREGNANCY_UNKNOWN": "Whether you are pregnant is not confirmed. The protocol requires it because some "
                         "of its medicines are not suitable in pregnancy.",
    "BREASTFEEDING_UNKNOWN": "Whether you are breastfeeding is not confirmed. The protocol requires it.",
    "ONSET_UNKNOWN": "When your symptoms started is not known. The protocol requires it.",
    "WEIGHT_REQUIRED": "Your weight is needed for this protocol and is not known.",
    "POPULATION_AGE": "This protocol does not cover your age group.",
    "POPULATION_PREGNANCY": "This protocol does not cover pregnancy or breastfeeding.",
    "SEE_DOCTOR_FIRST": "Your answers mean a doctor should see you first.",
    "NO_SUITABLE_MEDICINE": "None of the protocol's medicines is suitable for you without a clinician's review.",
}

# Patient information a protocol can require, in the order it is asked.
REQUIREMENT_ORDER = ("age", "illness_medicines", "allergies", "regular_medicines", "conditions",
                     "pregnancy", "breastfeeding", "weight", "onset", "name")
_REQUIREMENT_CODE = {
    "age": "AGE_UNKNOWN", "name": "NAME_MISSING", "allergies": "ALLERGIES_UNKNOWN",
    "regular_medicines": "REGULAR_MEDS_UNKNOWN", "illness_medicines": "ILLNESS_MEDS_UNKNOWN",
    "conditions": "CONDITIONS_UNKNOWN", "pregnancy": "PREGNANCY_UNKNOWN",
    "breastfeeding": "BREASTFEEDING_UNKNOWN", "weight": "WEIGHT_REQUIRED", "onset": "ONSET_UNKNOWN",
}


def _blocker(code: str, detail: str | None = None) -> dict:
    text = TEXT[code] + (f" ({detail})" if detail else "")
    return {"code": code, "text": text}


def _present(record: dict) -> list[str]:
    return [k for k, e in record["symptoms"].items() if e.get("status") == "present"]


def emergency_reasons(state: dict, record: dict, signals=()) -> list[str]:
    """Active warning signs (latest state, not earlier answers that were corrected)."""
    from app.clinical import warning_signs# local import avoids a cycle at start-up
    reasons = [str(s) for s in signals or []]
    for cid in warning_signs.active(state):
        reasons.append(f"warning sign: {warning_signs.short(cid)}")
    return list(dict.fromkeys(reasons))


def requirements(protocol: dict) -> dict:
    """Protocol-specific information requirements.

    A protocol's own ``requirements`` block wins. Without one, the requirements are
    derived from what can actually change a decision for this protocol: its
    medicines' allergy, interaction, condition and pregnancy rules and its
    eligibility block. Only these fields are asked for or block a draft.
    """
    explicit = protocol.get("requirements")
    options = protocol.get("medicine_options") or []
    eligibility = protocol.get("eligibility") or {}
    ingredients = [o.get("ingredient") for o in options if o.get("ingredient")]
    relevant_conditions = sorted({c for i in ingredients for c in (ck.ingredient(i).get("condition_cautions") or {})
                                  if c not in ("pregnancy", "regular alcohol use")})
    if explicit:
        fields = list(explicit.get("patient_information") or []) + list(explicit.get("medicine_safety") or []) \
            + list(explicit.get("clinical_findings") or [])
        if explicit.get("pregnancy") == "required":
            fields.append("pregnancy")
        if explicit.get("breastfeeding") == "required":
            fields.append("breastfeeding")
        if explicit.get("weight") == "required":
            fields.append("weight")
        relevant_conditions = explicit.get("relevant_conditions") or relevant_conditions
        review = explicit.get("clinician_review", "required")
    else:
        fields = ["name", "age", "onset"]
        if options:
            fields += ["allergies", "illness_medicines"]
            interacting = any(rule for rule in (ck.medicines().get("interactions") or [])
                              for i in ingredients
                              if {rule["a"], rule["b"]} & ({i} | {f"class:{c}" for c in ck.classes_of(i)}))
            if interacting:
                fields.append("regular_medicines")
            if relevant_conditions:
                fields.append("conditions")
        pregnancy_caution = any("pregnancy" in (ck.ingredient(i).get("condition_cautions") or {}) for i in ingredients)
        if eligibility.get("exclude_pregnancy") or pregnancy_caution:
            fields.append("pregnancy")
        if eligibility.get("exclude_pregnancy") and eligibility.get("exclude_breastfeeding", True):
            fields.append("breastfeeding")
        if eligibility.get("requires_weight"):
            fields.append("weight")
        review = "required"
    ordered = [f for f in REQUIREMENT_ORDER if f in fields]
    return {"fields": ordered, "relevant_conditions": relevant_conditions, "clinician_review": review,
            "min_age_years": eligibility.get("min_age_years"), "max_age_years": eligibility.get("max_age_years"),
            "exclude_pregnancy": bool(eligibility.get("exclude_pregnancy")),
            "exclude_breastfeeding": bool(eligibility.get("exclude_pregnancy")
                                          and eligibility.get("exclude_breastfeeding", True))}


def field_known(state: dict, record: dict, field: str) -> bool:
    profile = state["profile"]
    if field == "age":
        return profile.get("age") is not None and not profile.get("age_conflict")
    if field == "name":
        return bool(profile.get("name"))
    if field in ("allergies", "regular_medicines", "illness_medicines", "conditions"):
        return profile[field]["status"] in (patient_profile.NONE, patient_profile.REPORTED)
    if field == "pregnancy":
        return patient_profile.pregnancy_known(profile)
    if field == "breastfeeding":
        return patient_profile.breastfeeding_known(profile)
    if field == "weight":
        return profile.get("weight_kg") is not None
    if field == "onset":
        present = _present(record)
        return bool(present) and all(record["symptoms"][k].get("onset") for k in present)
    return True


def missing_requirements(state: dict, record: dict, protocol: dict) -> list[str]:
    return [f for f in requirements(protocol)["fields"] if not field_known(state, record, f)]


def _ineligible(state: dict, protocol: dict) -> list[dict]:
    """Eligibility failures that no further answer can fix."""
    profile = state["profile"]
    req = requirements(protocol)
    out = []
    age = profile.get("age")
    if patient_profile.is_minor(profile):
        out.append(_blocker("MINOR"))
    elif age is not None:
        low, high = req["min_age_years"], req["max_age_years"]
        if (low is not None and age < low) or (high is not None and age > high):
            out.append(_blocker("POPULATION_AGE"))
    if (req["exclude_pregnancy"] and profile.get("pregnancy") == "pregnant") or \
            (req["exclude_breastfeeding"] and profile.get("breastfeeding") == "yes"):
        out.append(_blocker("POPULATION_PREGNANCY"))
    return out


def _candidates(pattern_ids: list[str]) -> list[dict]:
    candidates = []
    for pattern_id in pattern_ids:
        found = ck.protocol_for([pattern_id])
        if found and found["id"] not in [c["id"] for c in candidates]:
            candidates.append(found)
    return candidates


def applicable_protocol(state: dict, record: dict, assessment: dict, signals=()) -> dict | None:
    """The approved, current, complete protocol that could still produce a draft for this
    patient, or None. Only then is the protocol's required information worth asking for."""
    if emergency_reasons(state, record, signals) or not _present(record):
        return None
    from app.clinical import warning_signs
    if any(warning_signs.urgency(c) == warning_signs.EMERGENCY for c in warning_signs.unclear(state)):
        return None
    candidates = _candidates([p["id"] for p in assessment.get("patterns") or []])
    if len(candidates) != 1:
        return None
    protocol = candidates[0]
    if not ck.protocol_authorized(protocol) or not _protocol_current(protocol):
        return None
    if not any(ck.option_complete(o) for o in protocol.get("medicine_options") or []):
        return None
    if _ineligible(state, protocol):
        return None
    return protocol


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
    """Decide whether a prescription draft can be prepared, and prepare its lines.

    Gates run in order and stop at the first one that makes further checks
    meaningless (an emergency, no protocol, an unapproved or dose-less protocol),
    so the reasons shown to the patient are the real ones rather than a list of
    every missing field.
    """
    from app.clinical import warning_signs
    profile = state["profile"]
    decision = {"eligible": False, "blockers": [], "protocol": None, "items": [], "excluded": [],
                "evidence": [], "missing": [], "requirements": None,
                "condition": {"ids": [], "labels": [], "status": DIAGNOSIS_STATUS_POSSIBLE}}
    blockers = decision["blockers"]
    pattern_ids = [p["id"] for p in assessment.get("patterns") or []]
    decision["condition"]["ids"] = pattern_ids
    decision["condition"]["labels"] = [p["label"] for p in assessment.get("patterns") or []]

    emergency = emergency_reasons(state, record, emergency_signals)
    if emergency:
        blockers.append(_blocker("EMERGENCY"))
        return decision
    unclear = [c for c in warning_signs.unclear(state) if warning_signs.urgency(c) == warning_signs.EMERGENCY]
    if unclear:
        blockers.append(_blocker("WARNING_SIGN_UNCLEAR", "; ".join(warning_signs.short(c) for c in unclear)))
        return decision
    if not _present(record):
        blockers.append(_blocker("NO_SYMPTOMS"))
        return decision
    if not pattern_ids:
        blockers.append(_blocker("NO_CONDITION"))
        return decision

    candidates = _candidates(pattern_ids)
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
    req = requirements(protocol)
    decision["requirements"] = req

    try:
        approval = ck.protocol_approval(protocol)
    except Exception:  # noqa: BLE001 - any database failure blocks safely
        blockers.append(_blocker("DB_UNAVAILABLE"))
        return decision
    if approval is None:
        blockers.append(_blocker("PROTOCOL_NOT_APPROVED"))
        if not _protocol_current(protocol, today):
            blockers.append(_blocker("PROTOCOL_OUTDATED", f"review was due {protocol.get('review_due')}"))
        return decision
    decision["protocol"]["approval"] = {
        "clinician": approval["full_name"], "council": approval["registration_council"],
        "registration": approval["registration_number"], "approved_at": approval["approved_at"]}
    if not _protocol_current(protocol, today):
        blockers.append(_blocker("PROTOCOL_OUTDATED", f"review was due {protocol.get('review_due')}"))
        return decision
    options = protocol.get("medicine_options") or []
    if not options:
        blockers.append(_blocker("NOT_INDICATED"))
        return decision
    if not any(ck.option_complete(o) for o in options):
        blockers.append(_blocker("NO_SUITABLE_MEDICINE",
                                 "the approved protocol does not specify complete prescribing details for any "
                                 "medicine"))
        return decision

    contradictions = [c for c in state.get("contradictions") or [] if not c.get("resolved")]
    if contradictions:
        blockers.append(_blocker("CONTRADICTORY_ANSWERS", "; ".join(c["text"] for c in contradictions)))

    ineligible = _ineligible(state, protocol)
    blockers.extend(ineligible)
    if not any(b["code"] == "MINOR" for b in ineligible):
        missing = missing_requirements(state, record, protocol)
        decision["missing"] = missing
        for field in missing:
            blockers.append(_blocker(_REQUIREMENT_CODE[field]))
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


def explain(decision: dict) -> dict:
    """Plain-language explanation of the prescription decision for the consultation report.

    Returns {"status": "draft_ready" | "not_prepared", "headline": str, "reasons": [str], "meaning": str}.
    """
    if decision.get("eligible"):
        return {"status": "draft_ready", "headline": "A prescription draft can be prepared for clinician review.",
                "reasons": [], "meaning": PENDING_LABEL + "."}
    codes = [b["code"] for b in decision.get("blockers") or []]
    reasons = [b["text"] for b in decision.get("blockers") or []]
    if "EMERGENCY" in codes or "WARNING_SIGN_UNCLEAR" in codes:
        meaning = "Your safety comes first: please get the urgent care described above."
    elif "PROTOCOL_NOT_APPROVED" in codes:
        meaning = ("This does not mean you need a prescription. For most situations like this the self-care and "
                   "pharmacy information above is the usual management; a doctor or pharmacist can advise on "
                   "doses.")
    elif "NOT_INDICATED" in codes:
        meaning = "The recommended management is the self-care advice above."
    elif set(codes) & set(_REQUIREMENT_CODE.values()):
        meaning = "Only the information listed above is needed; nothing else is required for this protocol."
    else:
        meaning = "A doctor can examine you and decide on treatment."
    return {"status": "not_prepared", "headline": "No prescription draft was prepared.",
            "reasons": reasons, "meaning": meaning}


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
            "breastfeeding": profile.get("breastfeeding"),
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
