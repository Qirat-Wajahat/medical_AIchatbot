"""Groq clinical-reasoning steps, with schema validation and explicit status.

Groq takes part in three decisions of every consultation turn:

1. Understanding the patient's message (``understand_patient_message`` +
   ``merge_understanding``): symptoms, negations, uncertainty, duration,
   progression, severity and possible warning signs the deterministic parser
   missed are merged into the consultation state.
2. Choosing the next question (``propose_next_question``): among the questions
   the engine says are clinically eligible, Groq picks the most useful one or
   decides that no optional question is worth asking.
3. Reasoning over the retrieved clinical evidence (``assess_possible_conditions``):
   for each possible explanation the clinical rules retrieved, which of the
   patient's facts support or contradict it, what is missing, and a short summary.

Safety boundaries, enforced here rather than in a prompt:

* Every response is validated against a schema. Structural failures are reported
  as ``status="invalid"`` and nothing from that response is used.
* Groq can add facts but never remove what the patient said; when it disagrees
  with the deterministic parser, the deterministic reading is kept and the
  conflict is recorded.
* A warning sign that only Groq noticed is recorded as *unclear*, which makes the
  engine ask the patient a clarification question. Groq can never declare an
  emergency or rule a warning sign out on its own.
* Explanations must be one of the retrieved patterns, and every supporting or
  contradicting fact must be one of the patient's own recorded facts.
* No doses, no prescriptions, no confirmed diagnoses (``_UNSAFE``).

Every result carries ``provider`` (groq | deterministic), ``status``
(validated | invalid | fallback) and, for a fallback, ``groq_outcome`` from
``groq_responder.last_outcome()`` (disabled, timeout, http_401_authentication, ...).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from typing import Iterable

from services import groq_responder
from services.groq_responder import generate_structured_response, is_enabled
from services.symptom_analyzer import SYMPTOM_ALIASES, EMERGENCY_ALIASES

logger = logging.getLogger(__name__)

_UNSAFE = re.compile(
    r"\b(?:prescrib|dose|dosage|mg|mcg|\bml\b|take\s+\d|take one|take two|"
    r"every \d|twice daily|three times|once daily|confirmed diagnosis|you have)\b",
    re.IGNORECASE,
)
_PROGRESSION = {"worse": "worse", "worsening": "worse", "getting worse": "worse", "better": "better",
                "improving": "better", "getting better": "better", "same": "same", "unchanged": "same",
                "staying the same": "same", "stable": "same"}
_SEVERITY = {"mild": "mild", "moderate": "moderate", "severe": "severe"}
NEXT_ACTIONS = ("self_care", "pharmacist", "see_doctor_soon", "see_doctor_today", "emergency")


def _request_id(payload: dict) -> str:
    raw = repr(sorted(payload.items(), key=lambda item: str(item[0]))).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _allowed_symptoms() -> set[str]:
    return set(SYMPTOM_ALIASES) | set(EMERGENCY_ALIASES)


def _clean_list(values, allowed: Iterable[str] | None = None, limit: int = 12) -> list[str]:
    allowed_set = {item.lower() for item in (allowed or [])}
    out = []
    for value in values if isinstance(values, list) else []:
        if not isinstance(value, str):
            continue
        text = re.sub(r"\s+", " ", value).strip()[:180]
        if not text or _UNSAFE.search(text):
            continue
        if allowed_set and text.lower() not in allowed_set:
            continue
        if text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- schema validation

def validate(obj, schema: dict) -> list[str]:
    """Structural validation. ``schema`` maps key -> (type, required) where type is
    "str", "str?", "list", "list[obj]" or ("enum", values). Returns the violations."""
    if not isinstance(obj, dict):
        return ["response is not a JSON object"]
    errors = []
    for key, (kind, required) in schema.items():
        if key not in obj or obj[key] is None:
            if required and not (kind == "str?"):
                errors.append(f"missing {key}")
            continue
        value = obj[key]
        if kind in ("str", "str?") and not isinstance(value, str):
            errors.append(f"{key} must be a string")
        elif kind == "list" and not isinstance(value, list):
            errors.append(f"{key} must be a list")
        elif kind == "list[obj]" and not (isinstance(value, list) and all(isinstance(v, dict) for v in value)):
            errors.append(f"{key} must be a list of objects")
        elif isinstance(kind, tuple) and kind[0] == "enum" and value not in kind[1]:
            errors.append(f"{key} must be one of {', '.join(kind[1])}")
    return errors


UNDERSTANDING_SCHEMA = {
    "understood_symptoms": ("list", True),
    "negated_symptoms": ("list", True),
    "uncertain_symptoms": ("list", False),
    "patient_context": ("list", False),
    "duration": ("str?", False),
    "progression": ("str?", False),
    "severity": ("str?", False),
    "warning_signals": ("list", False),
    "unknown_facts": ("list", False),
    "corrected_symptoms": ("list", False),
}
QUESTION_SCHEMA = {
    "selected_question_id": ("str?", False),
    "why": ("str?", False),
}
ASSESSMENT_SCHEMA = {
    # The per-explanation evidence review is the required core. The summary and the
    # suggested next step are optional: the next step shown always comes from the rules,
    # and the AI's suggestion can only make it more cautious.
    "explanations": ("list[obj]", True),
    "recommended_next_action": (("enum", NEXT_ACTIONS), False),
    "summary": ("str?", False),
    "medicine_safety_considerations": ("list", False),
    "missing_information": ("list", False),
}


# ---------------------------------------------------------------- results

def _reasoning_available() -> bool:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(is_enabled() and api_key and not api_key.lower().startswith(
        ("test-", "bench-", "mock-", "fake-", "sample-")
    ))


def fallback_result(capability: str, reason: str = "Groq unavailable or no API key",
                    outcome: str | None = None) -> dict:
    return {
        "provider": "deterministic",
        "capability": capability,
        "status": "fallback",
        "fallback_reason": reason,
        "groq_outcome": outcome or ("disabled" if not _reasoning_available() else groq_responder.last_outcome()),
    }


def _invalid(capability: str, errors: list[str]) -> dict:
    logger.warning("Groq %s output failed validation: %s", capability, "; ".join(errors)[:300])
    return {"provider": "groq", "capability": capability, "status": "invalid",
            "fallback_reason": "Groq returned output that failed validation",
            "validation_errors": errors[:6], "groq_outcome": "ok"}


def _call(capability: str, prompt: str, payload: dict, schema: dict, max_tokens: int, retry_invalid: int = 0):
    """Returns (response, None) or (None, result-to-return). ``retry_invalid``: extra attempts
    when the model answers but its output fails validation."""
    if not _reasoning_available():
        return None, fallback_result(capability, outcome="disabled")
    response, failed = _call_once(capability, prompt, payload, schema, max_tokens)
    while failed and failed.get("status") == "invalid" and retry_invalid > 0:
        retry_invalid -= 1
        response, failed = _call_once(capability, prompt, payload, schema, max_tokens)
    return response, failed


def _call_once(capability: str, prompt: str, payload: dict, schema: dict, max_tokens: int):
    response = generate_structured_response(prompt, payload, max_tokens=max_tokens)
    if response is None:
        outcome = groq_responder.last_outcome()
        if outcome in ("invalid_json", "not_json_object"):
            return None, _invalid(capability, [outcome.replace("_", " ")])
        return None, fallback_result(capability, f"Groq call failed ({outcome})", outcome)
    for key, (kind, required) in schema.items():
        # A lone string where an optional list belongs is accepted as a one-item list.
        if kind == "list" and not required and isinstance(response.get(key), str):
            response[key] = [response[key]]
    errors = validate(response, schema)
    if errors:
        return None, _invalid(capability, errors)
    return response, None


# ---------------------------------------------------------------- 1. understanding

def understand_patient_message(
    message: str,
    *,
    deterministic_context: dict,
    conversation_history: list[str] | None = None,
) -> dict:
    """Extract a validated view of one patient message."""
    allowed = _allowed_symptoms()
    prompt = (
        "You are the language-understanding step of a medical consultation assistant. "
        "Interpret the LATEST patient message in the light of the conversation history and the "
        "deterministic parser's reading. Your job is to catch what the parser missed: symptoms said "
        "in other words, negations ('no cough'), uncertainty ('maybe a temperature'), corrections "
        "('actually it started on Monday') and references ('it' = the fever). Never diagnose or advise. "
        "Return JSON with keys: understood_symptoms (symptoms the patient says they have NOW), "
        "negated_symptoms, uncertain_symptoms, corrected_symptoms (symptoms the patient now says they "
        "do NOT have after saying they did), patient_context (short neutral facts such as 'took paracetamol "
        "this morning'), duration (the patient's own words or null), progression (worse|better|same|null), "
        "severity (mild|moderate|severe|null), warning_signals (plain names of possible danger signs the "
        "patient described, e.g. 'difficulty breathing', 'chest pain', 'bleeding gums'), unknown_facts. "
        "Symptom names MUST come from allowed_symptoms."
    )
    payload = {
        "request_id": _request_id({"at": int(time.time()), "message": message[:80]}),
        "latest_message": message[:600],
        "conversation_history": [text[:400] for text in (conversation_history or [])[-8:]],
        "deterministic_context": deterministic_context,
        "allowed_symptoms": sorted(allowed),
    }
    response, failed = _call("patient_message_understanding", prompt, payload, UNDERSTANDING_SCHEMA, 500)
    if failed:
        return failed

    def enum(value, table):
        return table.get(value.strip().lower()) if isinstance(value, str) else None

    return {
        "provider": "groq",
        "capability": "patient_message_understanding",
        "status": "validated",
        "groq_outcome": "ok",
        "understood_symptoms": _clean_list(response.get("understood_symptoms"), allowed),
        "negated_symptoms": _clean_list(response.get("negated_symptoms"), allowed),
        "uncertain_symptoms": _clean_list(response.get("uncertain_symptoms"), allowed),
        "patient_context": _clean_list(response.get("patient_context"), limit=8),
        "duration": response.get("duration")[:60] if isinstance(response.get("duration"), str) else None,
        "progression": enum(response.get("progression"), _PROGRESSION),
        "severity": enum(response.get("severity"), _SEVERITY),
        "warning_signals": _clean_list(response.get("warning_signals"), limit=12),
        "unknown_facts": _clean_list(response.get("unknown_facts"), limit=12),
        "corrected_symptoms": _clean_list(response.get("corrected_symptoms"), allowed),
    }


_SHORT_ANSWER = re.compile(r"^(?:yes|yeah|yep|no|nope|nah|none|same|better|worse|mild|moderate|severe|"
                           r"not sure|i don'?t know|don'?t know|maybe|ok|okay|thanks|thank you|"
                           r"\d+(?:\.\d+)?\s*(?:c|f|°c|°f|degrees?)?)\W*$", re.IGNORECASE)


def needs_understanding(message: str) -> bool:
    """Whether a message is worth a Groq reading: not for one-word answers the rules parse."""
    text = re.sub(r"\s+", " ", (message or "").strip().lower())
    return bool(text) and not _SHORT_ANSWER.match(text) and len(text.split()) >= 3


def _tracker_key(name: str) -> str | None:
    from services import symptom_tracker
    mentions = symptom_tracker.parse(name.lower(), symptom_tracker.new_record()).mentions
    return mentions[0].key if mentions else None


def merge_understanding(understanding: dict, record: dict, state: dict, *, focus: str | None = None,
                        message: str = "") -> dict:
    """Apply a validated understanding to the consultation. Returns
    {"changes": [symptom changes for acknowledgement], "applied": [...], "conflicts": [...],
     "warnings_flagged": [concept ids marked unclear]}."""
    from services import symptom_tracker, warning_signs

    out = {"changes": [], "applied": [], "conflicts": [], "warnings_flagged": []}
    if understanding.get("status") != "validated":
        return out
    symptoms = record["symptoms"]
    turn = record.get("turn", 0)

    def add(name: str, status: str):
        key = _tracker_key(name)
        if not key:
            return
        entry = symptoms.get(key)
        if entry is None:
            change = symptom_tracker.add_symptom(record, key, status)
            if change:
                symptoms[key]["src"] = "ai"
                change["src"] = "ai"
                out["changes"].append(change)
                out["applied"].append(f"{status}:{key}")
        elif status == "present" and entry["status"] == "denied" and entry.get("updated_turn") == turn:
            out["conflicts"].append(f"{key}: parser read a denial, Groq read it as present; denial kept")
        elif status == "denied" and entry["status"] == "present" and entry.get("updated_turn") == turn:
            out["conflicts"].append(f"{key}: parser read it as present, Groq read a denial; present kept")

    for name in understanding.get("understood_symptoms") or []:
        add(name, "present")
    for name in understanding.get("negated_symptoms") or []:
        add(name, "denied")
    for name in understanding.get("uncertain_symptoms") or []:
        add(name, "possible")

    present = [k for k, e in symptoms.items() if e["status"] == "present"]
    duration = understanding.get("duration")
    if duration:
        onset = symptom_tracker.parse(duration.lower(), symptom_tracker.new_record()).onset
        undated = [k for k in present if not symptoms[k].get("onset")]
        if onset and undated:
            for key in undated:
                symptoms[key]["onset"] = onset
            out["changes"].append({"type": "onset", "onset": onset, "symptoms": undated, "src": "ai"})
            out["applied"].append(f"onset:{onset}")
    target = focus if focus in present else (present[0] if present else None)
    for field in ("progression", "severity"):
        value = understanding.get(field)
        if value and target and symptoms[target].get(field) is None:
            symptoms[target][field] = value
            out["changes"].append({"type": field, "value": value, "symptoms": [target], "src": "ai"})
            out["applied"].append(f"{field}:{value}")

    # Possible warning signs only Groq noticed: ask the patient, never decide for them.
    for signal in understanding.get("warning_signals") or []:
        for cid, mention in warning_signs.detect(signal.lower()).items():
            if mention.get("status") != "present" or warning_signs.status(state, cid) is not None:
                continue
            if warning_signs.detect((message or "").lower()).get(cid):
                continue            # the deterministic reading of the message already handled it
            warning_signs._set(state, cid, warning_signs.UNCLEAR, turn, "ai")
            out["warnings_flagged"].append(cid)
            out["applied"].append(f"warning_unclear:{cid}")
    return out


# ---------------------------------------------------------------- 2. next question

def propose_next_question(
    *,
    patient_context: dict,
    deterministic_candidates: list[dict],
) -> dict:
    """Choose among eligible questions; required safety checks cannot be skipped."""
    originals = {item.get("id"): item for item in deterministic_candidates
                 if isinstance(item, dict) and item.get("id")}
    candidates = [{
        "id": item.get("id"),
        "text": item.get("text"),
        "reason": item.get("reason"),
        "required": bool(item.get("required")),
    } for item in originals.values()]
    if not candidates:
        return fallback_result("adaptive_question", "No deterministic candidate remains")

    prompt = (
        "You decide the next question in a short, natural medical consultation. The patient should be "
        "asked as few questions as possible. Review the patient context and the eligible candidates "
        "(each says what it addresses and which decision it can change). Select the single candidate "
        "whose answer is most likely to change the safety assessment, the possible explanations, or the "
        "medicine-safety advice. A candidate marked required must be asked: never skip it or choose an "
        "optional question instead. If every candidate is optional and none would materially change the "
        "advice given what is already known, return selected_question_id null. Never invent questions. "
        "Return JSON with selected_question_id and why (one sentence)."
    )
    payload = {
        "request_id": _request_id({"capability": "adaptive_question", "candidates": len(candidates)}),
        "patient_context": patient_context,
        "deterministic_candidates": candidates,
    }
    response, failed = _call("adaptive_question", prompt, payload, QUESTION_SCHEMA, 300)
    if failed:
        return {**failed, "selected_question": None, "decision": "fallback"}

    selected = response.get("selected_question_id")
    required = any(item["required"] for item in candidates)
    why = response.get("why") if isinstance(response.get("why"), str) else ""
    if selected is None:
        if required:
            return {**fallback_result("adaptive_question", "Groq attempted to skip a required question", "ok"),
                    "selected_question": None, "decision": "fallback"}
        return {"provider": "groq", "capability": "adaptive_question", "status": "validated",
                "groq_outcome": "ok", "selected_question": None, "decision": "skip_optional",
                "why": why[:300]}
    if selected not in originals:
        return {**_invalid("adaptive_question", ["selected_question_id is not an eligible candidate"]),
                "status": "fallback", "selected_question": None, "decision": "fallback"}
    if required and not originals[selected].get("required"):
        return {**fallback_result("adaptive_question",
                                  "Groq selected an optional question over a required one", "ok"),
                "selected_question": None, "decision": "fallback"}
    return {"provider": "groq", "capability": "adaptive_question", "status": "validated", "groq_outcome": "ok",
            "selected_question": originals[selected], "decision": "ask", "why": why[:300]}


# ---------------------------------------------------------------- 3. evidence reasoning

_POSITIONAL = re.compile(r"\b(?:above|below|earlier in this|in this summary)\b", re.IGNORECASE)
_RANKING = re.compile(r"\bmost likely\b|\bprobably\b|\bdefinitely\b", re.IGNORECASE)


def _patient_summary(text: str, medicines: Iterable[str]) -> str:
    """Keep only sentences that neither name a medicine (the rules choose those), nor rank
    causes, nor point at other parts of the page."""
    from services import clinical_knowledge
    names = [m.lower().split(" (")[0] for m in medicines]
    kept = []
    for sentence in re.split(r"(?<=[.!])\s+", text.strip()):
        low = sentence.lower()
        if not sentence or _UNSAFE.search(sentence) or _POSITIONAL.search(sentence) or _RANKING.search(sentence):
            continue
        if any(name and name in low for name in names) or clinical_knowledge.find_medicines(low, fuzzy=False):
            continue
        kept.append(sentence)
    return " ".join(kept)[:500]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", str(text).lower()).strip()


def assess_possible_conditions(
    *,
    patient_context: dict,
    clinical_evidence: dict,
) -> dict:
    """Evidence-grounded reasoning over the explanations the clinical rules retrieved.

    ``patient_context["facts"]``: the patient's recorded facts (strings).
    ``clinical_evidence["approved_patterns"]``: retrieved patterns (id, label, explanation,
    evidence for/against, source). ``clinical_evidence["deterministic_next_action"]``.
    """
    patterns = [p for p in clinical_evidence.get("approved_patterns") or [] if isinstance(p, dict) and p.get("id")]
    facts = [f for f in patient_context.get("facts") or [] if isinstance(f, str)]
    prompt = (
        "You review clinical evidence for a consultation summary. Use ONLY the supplied "
        "explanations_to_review (each retrieved from a referenced clinical source) and the patient's recorded "
        "facts. For each explanation (keep its pattern_id), say how well the facts fit (strong|partial|weak), list supporting_facts and "
        "contradicting_facts copied EXACTLY from patient_facts, and list missing_information that would "
        "change the picture. Then give recommended_next_action (self_care|pharmacist|see_doctor_soon|"
        "see_doctor_today|emergency), medicine_safety_considerations relevant to the listed medicines "
        "and the patient's facts, and a plain-English summary of at most 3 sentences for the patient. "
        "The summary must not name or recommend any medicine (the medicine section does that), must not "
        "say which cause is 'most likely', and must not refer to other parts of the page. "
        "Never diagnose, never say a condition is confirmed, never give doses, never invent findings, "
        "examinations or test results. Keep every text short. Return exactly this JSON shape: "
        '{"explanations": [{"pattern_id": "...", "fit": "strong|partial|weak", "supporting_facts": ["..."], '
        '"contradicting_facts": ["..."], "missing_information": ["..."], "plain_summary": "..."}], '
        '"medicine_safety_considerations": ["..."], "missing_information": ["..."], '
        '"recommended_next_action": "...", "summary": "..."}. Include ALL of these keys. Every list must be a '
        'JSON array, even with one item.'
    )
    payload = {
        "request_id": _request_id({"capability": "assessment", "evidence": len(repr(clinical_evidence))}),
        "patient_facts": facts,
        "patient_context": {k: v for k, v in patient_context.items() if k != "facts"},
        # Same field names as the requested output, so the model has nothing to rename.
        "explanations_to_review": [{"pattern_id": p.get("id"), **{k: p.get(k) for k in (
            "label", "explanation", "why", "against", "unknown", "needs_examination", "source")}}
            for p in patterns],
        "medicines": clinical_evidence.get("medicines") or [],
        "deterministic_next_action": clinical_evidence.get("deterministic_next_action"),
    }
    if not patterns:
        return fallback_result("possible_condition_assessment",
                               "No clinical pattern was retrieved, so there is no evidence to reason over",
                               "not_called")
    response, failed = _call("possible_condition_assessment", prompt, payload, ASSESSMENT_SCHEMA, 1600,
                             retry_invalid=1)
    if failed:
        return failed

    known = {p["id"] for p in patterns}
    fact_index = {_norm(f): f for f in facts}
    explanations, dropped = [], 0
    for item in response.get("explanations") or []:
        pid = item.get("pattern_id")
        if pid not in known:
            dropped += 1
            continue
        fit = item.get("fit") if item.get("fit") in ("strong", "partial", "weak") else "partial"

        def grounded(values):
            out = []
            for value in values if isinstance(values, list) else []:
                hit = fact_index.get(_norm(value)) if isinstance(value, str) else None
                if hit and hit not in out:
                    out.append(hit)
            return out

        summary = item.get("plain_summary") if isinstance(item.get("plain_summary"), str) else ""
        explanations.append({
            "pattern_id": pid, "fit": fit,
            "supporting_facts": grounded(item.get("supporting_facts")),
            "contradicting_facts": grounded(item.get("contradicting_facts")),
            "missing_information": _clean_list(item.get("missing_information"), limit=4),
            "plain_summary": "" if _UNSAFE.search(summary) else summary[:300],
        })
    if not explanations:
        return _invalid("possible_condition_assessment",
                        ["no explanation referred to a retrieved clinical pattern"])
    summary = response.get("summary") if isinstance(response.get("summary"), str) else ""
    medicines = {str(m).lower() for m in clinical_evidence.get("medicines") or []}
    considerations = [c for c in _clean_list(response.get("medicine_safety_considerations"), limit=4)
                      if not medicines or any(m in c.lower() for m in medicines)]
    return {
        "provider": "groq",
        "capability": "possible_condition_assessment",
        "status": "validated",
        "groq_outcome": "ok",
        "explanations": explanations,
        "explanations_dropped": dropped,
        "recommended_next_action": response.get("recommended_next_action"),
        "medicine_safety_considerations": considerations,
        "missing_information": _clean_list(response.get("missing_information"), limit=5),
        "summary": _patient_summary(summary, clinical_evidence.get("medicines") or []),
    }
