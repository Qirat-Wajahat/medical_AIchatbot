"""Consultation manager: the general-physician workflow on top of the symptom record.

Stages (``state["stage"]``):
    listening   the patient describes their complaints; Anna acknowledges and
                acknowledges the opening before asking any necessary questions
    questions   warning signs and complaint-specific questions
    profile     only the personal details that a medicine-safety check or an
                approved protocol actually needs
    assessed    a structured assessment and care plan has been given

Clinical state kept here (plain JSON, in the Flask session):
    profile        patient-reported facts; unknown is never "none"   (patient_profile)
    findings       measured or answered findings (temperature, hydration, ...)
    warnings       warning-sign concepts and their latest status    (warning_signs)
    contradictions unresolved contradictory answers
    corrections    answers the patient corrected (latest value wins)
    qlog           every question asked, with the tier that justified it

Essential safety checks use clinical pathways in data/clinical/clinical_rules.json.
Optional follow-ups are generated from conversation context by the language model.
Every clinical statement is assembled from data/clinical/*.json through
app/clinical/clinical_knowledge.py.
"""

from __future__ import annotations

import hashlib
import json
import re

from app.ai import ai_reasoning
from app.clinical import clinical_knowledge as ck
from app.clinical import medicine_fit
from app.conversation import patient_profile
from app.prescriptions import prescription_engine
from app.clinical import product_examples
from app.clinical import consultation_questions
from app.conversation import symptom_tracker
from app.clinical import warning_signs

_ASSESSMENT_REQUEST = re.compile(
    r"\b(?:what (?:could|might|can|would) (?:it|this|that|these|my symptoms) be|"
    r"what(?:'s| is) wrong with me|what do (?:i|you think i) have|what (?:might|could) i have|"
    r"possible (?:causes?|reasons?|conditions?|diagnos\w+)|what (?:is|could be|might be) causing|"
    r"your (?:assessment|opinion|diagnosis)|what(?:'s| is) (?:the|my) (?:diagnosis|assessment)|"
    r"diagnose me|is (?:it|this) (?:dengue|typhoid|malaria|covid|flu|influenza|serious|an infection)|"
    r"do i have (?:dengue|typhoid|malaria|covid|flu|influenza|an infection))\b")
_PLAN_REQUEST = re.compile(
    r"\b(?:what should i do|what (?:can|should) i do|treatment|treatment plan|how (?:do|can|should) i "
    r"(?:treat|get better|recover)|what (?:medicines?|medications?|tablets?) (?:should|can|could|do) i|"
    r"what (?:can|should) i take|prescri\w+|give me (?:a |some )?medicine|which medicine)\b")
_TEMPERATURE = re.compile(r"(?P<v>\d{2,3}(?:\.\d)?)\s*(?:°|degrees?|deg)?\s*(?P<u>c|f|celsius|fahrenheit)?\b")
_NOT_MEASURED = re.compile(r"\b(?:no|not|didn't|did not|haven't|have not|don't|do not)\b.{0,25}"
                           r"\b(?:check|checked|measure|measured|thermometer|take it|taken it)\b|"
                           r"\bno thermometer\b|^no\b|\bnot measured\b")
_YES_NO = re.compile(r"^(?:yes|yeah|yep|no|nope|none|nothing|not sure|skip|i don't know|n/?a)\b")
_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                 "eight": 8, "nine": 9, "ten": 10, "a few": 3, "a couple of": 2, "couple of": 2, "several": 4}
_CONSULTATION_KINDS = ("profile", "focus", "features", "finding", "warning", "warning_followup", "ai_followup", "learned")
# "Hello, my name is Qirat" is a greeting or introduction, not an answer to a clinical question.
_GREETING_OR_INTRO = re.compile(r"^(?:hello|hi|hey|salam|assalam\w*|good (?:morning|afternoon|evening))\b"
                                r"|^(?:my name is|call me)\b")


# ---------------------------------------------------------------- state

_LEARNED_KEPT = 6          # the state travels in a cookie, so only the latest answers are kept


def new_state() -> dict:
    return {"stage": "listening", "profile": patient_profile.new_profile(), "findings": {},
            "notes": [], "assessed": None, "turn_of_assessment": None, "contradictions": [],
            "warnings": {}, "corrections": [], "qlog": [], "question_history": [], "learned": {},
            "wants_medicine": False,          # asked for a medicine: only the necessary checks come first
            "medicine_checks_done": False}    # asked again without answering them: shown with a caution instead


def ensure(value) -> dict:
    state = value if isinstance(value, dict) else new_state()
    for key, default in new_state().items():
        state.setdefault(key, default)
    state["profile"] = patient_profile.ensure(state.get("profile"))
    for key, kind in (("findings", dict), ("contradictions", list), ("warnings", dict), ("corrections", list),
                      ("qlog", list), ("question_history", list), ("learned", dict)):
        if not isinstance(state.get(key), kind):
            state[key] = kind()
    return state


def _contradiction(state: dict, key: str, text: str) -> None:
    """Record an unresolved contradiction once; prescription drafts stay blocked until a clinician clarifies."""
    if not any(c["key"] == key and not c.get("resolved") for c in state["contradictions"]):
        state["contradictions"].append({"key": key, "text": text, "resolved": False})


def _correction(state: dict, text: str) -> None:
    if text not in state["corrections"]:
        state["corrections"].append(text)
        del state["corrections"][:-6]


def wants_assessment(text: str) -> bool:
    return bool(_ASSESSMENT_REQUEST.search((text or "").lower()))


def wants_plan(text: str) -> bool:
    return bool(_PLAN_REQUEST.search((text or "").lower()))


def answers_pending(state: dict, record: dict, text: str, raw: str) -> bool:
    """True when ``text`` reads as an answer to a consultation question we asked."""
    pending = record.get("pending") or {}
    if pending.get("kind") not in _CONSULTATION_KINDS:
        return False
    if patient_profile.is_question(text):
        return False
    probe = patient_profile.ensure(json.loads(json.dumps(state["profile"])))
    if patient_profile.parse(text, probe, pending, raw=raw):
        return True
    if pending.get("kind") != "profile":
        if _GREETING_OR_INTRO.match(text.strip().lower()):
            return False
        return True          # short replies such as "38.5", "no", "a little" answer the question
    return bool(_YES_NO.match(text.strip().lower()))


def carries_profile_facts(state: dict, text: str, raw: str) -> bool:
    """Volunteered facts: "I took Panadol", "I'm 25", "I'm allergic to penicillin"."""
    if patient_profile.is_question(text):
        return False
    probe = patient_profile.ensure(json.loads(json.dumps(state["profile"])))
    changes = patient_profile.parse(text, probe, None, raw=raw)
    return any(c["type"] not in ("medicine_repeat",) for c in changes)


# ---------------------------------------------------------------- per-turn update

def _active(record: dict) -> list[str]:
    return [k for k, e in record["symptoms"].items() if e.get("status") == "present"]


def _parse_temperature(text: str) -> dict | None:
    for match in _TEMPERATURE.finditer(text):
        value = float(match.group("v"))
        unit = (match.group("u") or "").lower()[:1]
        if not unit:
            unit = "f" if 93 <= value <= 110 else "c" if 34 <= value <= 43 else ""
        if unit == "f" and 93 <= value <= 110:
            return {"c": round((value - 32) * 5 / 9, 1), "text": f"{value:g} °F"}
        if unit == "c" and 34 <= value <= 43:
            return {"c": value, "text": f"{value:g} °C"}
    return None


def _pathway_question(qid: str) -> dict | None:
    for spec in consultation_questions.pathways().values():
        for question in spec.get("questions") or []:
            if question["id"] == qid:
                return question
    return None


def _profile_acks(state: dict, changes: list[dict], out: dict) -> None:
    profile = state["profile"]
    for change in changes:
        kind = change["type"]
        if kind == "age":
            if change.get("previous") is not None:
                out["acks"].append(f"Thanks, I've corrected your age to {change['value']}.")
                _correction(state, f"Age corrected from {change['previous']} to {change['value']}.")
            else:
                out["acks"].append(f"Thank you, I've noted your age as {profile['age_text']}.")
        elif kind == "age_conflict":
            _contradiction(state, "age", f"age given as {change['previous']} and as {change['value']}")
            out["follow_up"] = {"id": "profile:confirm_age", "kind": "profile", "field": "confirm_age",
                                "symptoms": [],
                                "text": f"Earlier you told me you are {change['previous']}, and now "
                                        f"{change['value']}. Which age is correct?"}
        elif kind == "illness_medicine":
            ings = [ck.short_name(i).lower() for i in change["ingredients"]]
            what = f"{change['value']} ({', '.join(ings)})" if ings and change["value"].lower() not in ings \
                else change["value"]
            out["acks"].append(f"I've noted that you have taken {what} for these symptoms.")
            if change["value"] == "an unnamed medicine":
                out["follow_up"] = {"id": "profile:medicine_name", "kind": "profile",
                                    "field": "medicine_name", "symptoms": [],
                                    "text": "Do you know the name of the medicine you took?"}
        elif kind == "regular_medicine":
            out["acks"].append(f"I've noted that you take {change['value']} regularly.")
        elif kind == "illness_none":
            out["acks"].append("Okay, no medicine taken for this so far.")
        elif kind == "regular_none":
            out["acks"].append("Okay, no regular medicines.")
        elif kind == "allergy":
            if change.get("previous_status") == patient_profile.NONE:
                _contradiction(state, f"allergy:{change['value']}",
                               f"no allergies reported, then an allergy to {change['value']}")
                out["notes"].append(f"Earlier you said you had no allergies; I've now recorded an "
                                    f"allergy to {change['value']}. Please correct me if that's wrong.")
            else:
                out["acks"].append(f"I've noted your allergy to {change['value']}.")
        elif kind == "allergy_contradiction":
            _contradiction(state, "allergy_none", f"allergy to {', '.join(change['items'])} reported, then none")
            out["notes"].append(
                f"Earlier you mentioned an allergy to {', '.join(change['items'])}, so I've kept it on "
                "record. If that was a mistake, tell me which allergy to remove.")
        elif kind == "allergies_none":
            out["acks"].append("Okay, no known allergies.")
        elif kind == "allergies_not_sure":
            out["acks"].append("That's okay. I'll record your allergy status as unknown, not as \"no allergies\", "
                               "and point out where it matters.")
        elif kind == "allergy_unspecified":
            out["follow_up"] = {"id": "profile:allergy_detail", "kind": "profile", "field": "allergies",
                                "symptoms": [], "text": "What are you allergic to?"}
        elif kind == "condition":
            out["acks"].append(f"I've noted that you have {change['value']}.")
        elif kind == "conditions_none":
            out["acks"].append("Okay, no long-term medical conditions.")
        elif kind == "conditions_not_sure":
            out["acks"].append("That's okay.")
        elif kind == "pregnancy":
            value = change["value"]
            if value == "pregnant":
                out["acks"].append("Thank you for telling me you're pregnant. I'll take that into account.")
            elif value == "not_possible":
                out["acks"].append("Thank you, I've noted that pregnancy isn't possible for you.")
            elif value == "no":
                out["acks"].append("Thank you, I've noted that you're not pregnant.")
            elif value == "not_sure":
                out["acks"].append("Thank you. I'll treat pregnancy as possible, so I'll point out any medicine "
                                   "that needs care in pregnancy.")
        elif kind == "breastfeeding" and change["value"] == "yes":
            out["acks"].append("Thank you, I've noted that you are breastfeeding.")
        elif kind == "pregnancy_unclear":
            out["follow_up"] = {"id": "profile:pregnancy_detail", "kind": "profile",
                                "field": "pregnancy_breastfeeding", "symptoms": [],
                                "text": "Thank you. Are you pregnant, breastfeeding, or both?"}
        elif kind == "declined":
            out["acks"].append("That's fine.")
        elif kind == "name":
            out["acks"].append(f"Thank you, {change['value'].split()[0]}.")
        elif kind == "weight":
            out["acks"].append(f"I've noted your weight as {change['value']:g} kg.")


def _warning_update(state: dict, record: dict, text: str, pending: dict, out: dict) -> None:
    turn = record.get("turn", 0)
    present = {k for k, e in record["symptoms"].items() if e["status"] in ("present", "possible")}
    result = warning_signs.apply(state, text, pending, turn, present=present)
    painful = (record["symptoms"].get("painful swallowing") or {}).get("status") == "present"
    # One acknowledgement for a corrected screen answer, not one per sign as well.
    covered = {m for change in result["changes"] if change.get("corrected") and change["concept"].startswith("any:")
               for m in change["concept"][4:].split("+")}
    out["warning_concepts"] = [change["concept"] for change in result["changes"]]
    for change in result["changes"]:
        cid, after = change["concept"], change["after"]
        if cid.startswith("any:") and change.get("superseded"):
            continue
        name = warning_signs.short(cid)
        if change.get("corrected"):
            if cid.startswith("any:"):
                _correction(state, f"Warning-sign answer corrected: you first answered yes to \"{name}\", "
                                   "then told me you have none of these.")
            else:
                _correction(state, f"Warning sign corrected: {warning_signs.label(cid)} is not present "
                                   f"(earlier recorded as {change['before']}).")
            out["acks"].append(f"Thanks for correcting that. I've updated my notes: you are not having {name}, "
                               "so I'm no longer treating it as a warning sign.")
            out["notes"].append(f"If you do develop {name}, please get urgent medical help straight away.")
        elif after == warning_signs.NOT_PRESENT and change["before"] == warning_signs.UNCLEAR:
            if cid == "difficulty_swallowing" and painful:
                out["acks"].append("Thank you for clarifying. I've noted that swallowing is painful, but you are "
                                   "not having difficulty swallowing.")
            else:
                out["acks"].append(f"Thank you for clarifying. I've noted that you are not having {name}.")
        elif after == warning_signs.NOT_PRESENT and change["source"] == "answer":
            out.setdefault("_denied", []).append(name)
        elif after == warning_signs.NOT_PRESENT and change["source"] == "volunteered":
            if cid not in covered:
                out["acks"].append(f"I've also noted that you are not having {name}.")
        elif after == warning_signs.RESOLVED:
            out["notes"].append(f"I've noted that the {name} has gone. If it comes back, please get urgent "
                                "medical help.")
    denied = out.pop("_denied", [])
    if denied:
        if len(denied) == 1:
            out["acks"].append(f"Okay, no {re.sub(r'^(?:a|an) ', '', denied[0])}.")
        else:
            out["acks"].append(f"Okay, I've noted that you have none of these: {', '.join(denied[:-1])} "
                               f"or {denied[-1]}.")
    if result["new_present"]:
        out["urgent"] = warning_signs.advice(result["new_present"])
        out["urgent_concepts"] = list(result["new_present"])
        out["urgent_level"] = (warning_signs.EMERGENCY if any(
            warning_signs.urgency(c) == warning_signs.EMERGENCY for c in result["new_present"])
            else warning_signs.URGENT)
    for cid in result.get("still_unclear") or []:
        name = warning_signs.short(cid)
        out["notes"].append(f"I still can't be sure whether you have {name}, so I'll record it as unclear rather "
                            f"than ruling it out. To be safe, please get medical help urgently if you do have {name}, "
                            "and a clinician should check this today.")
    for cid in result["clarify"]:
        if warning_signs.clarification_count(state, cid) == 0 and not out.get("follow_up"):
            out["follow_up"] = {"id": f"clarify:{cid}", "kind": "warning", "symptoms": [], "concepts": [cid],
                                "clarify": True, "text": warning_signs.clarify_text(cid)}
            if pending.get("kind") == "warning" and painful and cid == "difficulty_swallowing":
                out["acks"].append("Thank you. Pain when swallowing is common with a sore throat, but it is "
                                   "different from difficulty swallowing, so I'd like to check.")
        elif warning_signs.clarification_count(state, cid) > 0:
            out["notes"].append(f"I still can't be sure whether you have {warning_signs.short(cid)}. To be safe, "
                                f"please get medical help urgently if you have {warning_signs.short(cid)}.")
    for cid in result["confirm"]:
        qid = f"confirm:{cid}"
        if qid not in (record.get("asked") or []) and not out.get("follow_up"):
            out["follow_up"] = {"id": qid, "kind": "warning_followup", "symptoms": [], "concepts": [cid],
                                "text": warning_signs.confirm_text(cid)}
            if warning_signs.urgency(cid) == warning_signs.EMERGENCY:
                out["notes"].append("Until you tell me clearly that you don't have "
                                    f"{warning_signs.short(cid)}, please keep treating this as an emergency "
                                    "and call your local emergency number.")
        else:
            out["notes"].append(f"Because you told me about {warning_signs.short(cid)}, I'm keeping my advice to "
                                "get urgent medical care. If I misunderstood, tell me clearly that you don't "
                                f"have {warning_signs.short(cid)}.")


def _natural(items: list[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def update(state: dict, record: dict, text: str, raw: str, pending: dict | None,
           yes: bool, no: bool, statuses_before: dict, mentions=()) -> dict:
    """Apply one message to the consultation. Returns
    {"acks": [str], "notes": [str], "urgent": str | None, "urgent_level", "follow_up": dict | None}."""
    out = {"acks": [], "notes": [], "urgent": None, "urgent_level": None, "urgent_concepts": [],
           "follow_up": None}
    profile = state["profile"]
    pending = pending or {}
    thresholds = ck.rules().get("temperature") or {}
    mentions = set(mentions or ())

    # 1) profile facts. A message that reports symptoms ("No cough") is not read as the
    #    answer to a profile question ("Have you taken any medicine?").
    profile_pending = pending if (pending.get("kind") == "profile" and not mentions) else None
    _profile_acks(state, patient_profile.parse(text, profile, profile_pending, raw=raw), out)
    if pending.get("field") == "illness_medicines" and yes and not profile["illness_medicines"]["items"]:
        out["follow_up"] = {"id": "profile:medicine_name", "kind": "profile", "field": "medicine_name",
                            "symptoms": [], "text": "Which medicine did you take, and when?"}

    duplicates = ck.duplicate_warnings(profile["illness_medicines"]["items"]
                                       + profile["regular_medicines"]["items"])
    for warning in duplicates:
        if warning not in state["notes"]:
            state["notes"].append(warning)
            out["notes"].append(warning)

    # 2) temperature reported at any time ("fever of 102", "38.5")
    raw_lower = (raw or text).lower()
    asked_temperature = pending.get("id") == "focus:temperature" or "thermometer" in str(pending.get("text", ""))
    if asked_temperature or re.search(r"\b(?:temp|temperature|fever|reading)|°", raw_lower):
        # The raw message keeps decimals ("38.5"); the typo-normalised text splits them.
        reading = _parse_temperature(raw_lower)
        if reading:
            state["findings"]["temperature"] = {"measured": True, **reading}
            out["acks"].append(f"I've noted a temperature of {reading['text']}.")
            if reading["c"] >= thresholds.get("high_c", 39.4):
                out["notes"].append(
                    f"A temperature of {reading['text']} is high. Please contact a doctor today, and "
                    "sooner if you also have any warning signs.")
        elif asked_temperature and _NOT_MEASURED.search(text):
            state["findings"]["temperature"] = {"measured": False}
            out["acks"].append("Okay. If you can, measure it with a thermometer; the reading helps a "
                               "doctor judge how high the fever is.")

    # 3) warning signs: answers, clarifications, corrections and volunteered statements
    _warning_update(state, record, text, pending, out)

    # 3b) an answer to a question the AI physician or the trained models asked is kept as a fact
    if pending.get("kind") in ("ai_followup", "learned") and pending.get("text") and raw.strip():
        answer = "yes" if yes else "no" if no else raw.strip()[:80]
        qid = pending["id"].split(":", 1)[1]
        state["learned"][qid] = {"q": pending["text"][:120], "answer": answer}
        for old in list(state["learned"])[:-_LEARNED_KEPT]:
            del state["learned"][old]

    # 4) feature screens ("Do you have a fever, cough, runny nose or swollen glands?")
    if pending.get("kind") == "features":
        features = [f for f in pending.get("features") or []]
        unknown = [f for f in features if not consultation_questions._known_feature(record, f)]
        named = [f for f in features if f in mentions]
        if no and not named and unknown:
            for key in unknown:
                symptom_tracker.add_symptom(record, key, "denied")
            if len(features) == 1:
                out["acks"].append(f"Okay, no {symptom_tracker.label(record, features[0])}.")
            else:
                out["acks"].append("Okay, none of those.")
        elif yes and not named and unknown:
            if len(features) == 1:
                change = symptom_tracker.add_symptom(record, features[0], "present")
                if change:
                    out["acks"].append(f"I've added {symptom_tracker.label(record, features[0])}.")
            elif not pending.get("id", "").startswith("features_which"):
                names = [symptom_tracker._LEXICON[f][0] for f in unknown]
                out["follow_up"] = {"id": "features_which:" + pending["id"].split(":", 1)[1], "kind": "features",
                                    "symptoms": [], "features": unknown,
                                    "text": "Which of these have you noticed: " + _natural(names).replace(" or ", ", or ")
                                            + "?"}

    # 5a) findings the patient volunteered ("lower abdominal pain" answers "Where is the pain?")
    lowered = raw.lower()
    for pathway in consultation_questions.pathways().values():
        for qspec in pathway.get("questions") or []:
            pattern = qspec.get("volunteered")
            if qspec.get("type") != "finding" or not pattern or qspec["id"] in state["findings"]:
                continue
            match = re.search(pattern, lowered)
            if match:
                state["findings"][qspec["id"]] = {"answer": "described", "text": match.group(0)[:80]}

    # 5) findings ("Are you able to drink fluids normally?", "Where is the pain?")
    if pending.get("kind") == "finding" and pending.get("finding") != "temperature":
        spec = _pathway_question(pending["finding"]) or {}
        answer = "yes" if yes else "no" if no else None
        if answer:
            state["findings"][spec.get("id", pending["finding"])] = {"answer": answer}
            if answer == spec.get("concern_on") and spec.get("concern_text"):
                out["notes"].append(spec["concern_text"])
        elif spec.get("free_text") and raw.strip():
            state["findings"][spec["id"]] = {"answer": "described", "text": raw.strip()[:80]}
            out["acks"].append("Thank you, I've noted that.")
        elif raw.strip():
            state["findings"][spec.get("id", pending["finding"])] = {"answer": "unclear", "text": raw[:80]}

    # 6) contradictions in symptom status (no "actually" or "gone now" wording)
    for key, before in (statuses_before or {}).items():
        entry = record["symptoms"].get(key)
        if not entry or entry["status"] == before:
            continue
        if before == "denied" and entry["status"] == "present":
            _contradiction(state, f"symptom:{key}", f"{entry['label']} first denied, then reported")
            out["notes"].append(f"Earlier you told me you didn't have {entry['label']}; I've now recorded it as "
                                "present. Please correct me if that's not right.")
        elif before == "present" and entry["status"] == "denied":
            _contradiction(state, f"symptom:{key}", f"{entry['label']} first reported, then denied")
            out["notes"].append(f"Earlier you mentioned {entry['label']}; I've now recorded that you "
                                "don't have it. Please correct me if that's not right.")

    if not profile.get("age_conflict"):
        for item in state["contradictions"]:
            if item["key"] == "age":
                item["resolved"] = True       # the patient confirmed which age is correct
    if state["stage"] == "listening" and pending.get("kind") == "other_symptoms":
        state["stage"] = "questions"
    return out


# ---------------------------------------------------------------- questions

def treatment_outlook(state: dict, record: dict, signals=()) -> dict:
    """What treatment information the assessment will contain, so treatment questions are
    asked only when they can change it."""
    assessment = assess(state, record)
    pattern_ids = [p["id"] for p in assessment["patterns"]]
    protocol = ck.protocol_for(pattern_ids)
    # Without a protocol the AI model names medicines, so allergies and current medicines matter just as much.
    medicine_information = bool((protocol and protocol.get("medicine_options"))
                                or ai_reasoning.reasoning_available()) and \
        not warning_signs.active_emergency(state)
    approved = prescription_engine.applicable_protocol(state, record, assessment, signals)
    return {"medicine_information": medicine_information, "approved_protocol": approved,
            "protocol": protocol}


def next_question(state: dict, record: dict, signals=()) -> dict | None:
    """Return a required safety or medicine question, if one remains."""
    return consultation_questions.next_question(
        state, record, lambda: treatment_outlook(state, record, signals)
    )


def question_candidates(state: dict, record: dict, signals=()) -> list[dict]:
    """Required safety and medicine checks; optional questions are generated by Groq."""
    return consultation_questions.question_candidates(
        state, record, lambda: treatment_outlook(state, record, signals)
    )


def mark_unreported_features_denied(record: dict) -> None:
    """Mark active pathway features absent after the patient denies any other symptoms."""
    consultation_questions.mark_unreported_features_denied(record)


# Why the consultation's own follow-up questions are asked (the engine's questions carry a reason already).
_FOLLOW_UP_REASONS = (
    ("clarify:", {"tier": "safety", "addresses": "whether a warning sign is really present or the answer "
                                                 "described a common, less serious feature",
                  "affects": ["safety"]}),
    ("confirm:", {"tier": "safety", "addresses": "whether an emergency sign is still present",
                          "affects": ["safety"]}),
    ("features_which:", {"tier": "assessment", "addresses": "which of the listed symptoms are present",
                         "affects": ["assessment"]}),
    ("profile:confirm_age", {"tier": "medicine_safety", "addresses": "which of two different ages is correct",
                             "affects": ["treatment"]}),
    ("profile:", {"tier": "medicine_safety", "addresses": "details of a medicine-safety answer",
                  "affects": ["treatment"]}),
)


def note_asked(state: dict, question: dict | None) -> None:
    """Bookkeeping when a question is put to the patient."""
    if not question:
        return
    if not (question.get("reason") or {}).get("tier"):
        reason = next((r for prefix, r in _FOLLOW_UP_REASONS if question["id"].startswith(prefix)), None)
        if reason:
            question["reason"] = dict(reason)
    consultation_questions.log(state, question)
    if question.get("text"):
        history = state.setdefault("question_history", [])
        if question["text"] not in history:
            history.append(question["text"][:240])
            del history[:-12]
    if question.get("clarify"):
        for cid in question.get("concepts") or []:
            warning_signs.mark_clarification_asked(state, cid)


def emergency_active(state: dict) -> list[str]:
    return warning_signs.active_emergency(state)


def _still_open(state: dict, record: dict, question: dict) -> bool:
    """True when the question we asked is still unanswered."""
    qid = question.get("id") or ""
    kind, _, target = qid.partition(":")
    profile = state["profile"]
    if kind == "profile":
        if target == "name":
            return not profile.get("name") and not profile.get("name_declined")
        if target in ("age", "confirm_age"):
            return (profile.get("age") is None and not patient_profile.declined(profile, "age")) \
                or bool(profile.get("age_conflict"))
        if target in ("conditions", "allergies", "regular_medicines", "illness_medicines"):
            return profile[target]["status"] == patient_profile.UNKNOWN
        if target == "medicines_allergies":
            return all(profile[f]["status"] == patient_profile.UNKNOWN for f in ("illness_medicines", "allergies"))
        if target in ("pregnancy", "pregnancy_breastfeeding"):
            return not patient_profile.pregnancy_known(profile) and profile.get("pregnancy") != "not_sure"
        if target == "breastfeeding":
            return not patient_profile.breastfeeding_known(profile)
        return False
    if kind in ("features", "focus") and question.get("features"):
        return any(not consultation_questions._known_feature(record, f) for f in question["features"])
    if kind == "finding":
        return target not in (state.get("findings") or {})
    if kind == "warning":
        return any(warning_signs.status(state, c) is None for c in question.get("concepts") or [])
    entry = record["symptoms"].get(target)
    if kind in ("onset", "progression", "severity") and entry:
        return entry.get(kind) is None and entry.get("status") == "present"
    return False


def reopen_interrupted(state: dict, record: dict, pending: dict, changes: list[dict]) -> bool:
    """Re-ask an unanswered structured question once, including after a subject change."""
    qid = (pending or {}).get("id")
    if not qid or not _still_open(state, record, pending):
        return False
    elsewhere = any(change["type"] in ("added", "possible", "now_present", "onset", "progression",
                                       "severity", "resolved", "denied", "already_noted")
                    for change in changes)
    reopened = state.setdefault("reopened", [])
    if not elsewhere or qid in reopened:
        if qid in reopened or pending.get("kind") not in (
                "onset", "progression", "severity", "finding", "focus", "features", "profile"):
            return False
    reopened.append(qid)
    if qid in record.get("asked", []):
        record["asked"].remove(qid)
    return True


REOPEN_LEAD = "Coming back to my earlier question."


def lead_in(question: dict | None, record: dict, state: dict | None = None) -> str:
    """A short transition that says why a new kind of question is coming."""
    if not question:
        return ""
    if state and question.get("id") in (state.get("reopened") or []):
        return REOPEN_LEAD
    tier = (question.get("reason") or {}).get("tier", "")
    if state is None or not tier:
        return ""
    earlier = {entry[1] for entry in state.get("qlog") or []}
    if tier == "medicine_safety" and "medicine_safety" not in earlier:
        return "Before I share treatment information, I need to check a couple of things for your safety."
    if tier.startswith("protocol:") and not any(t.startswith("protocol:") for t in earlier):
        return ("A clinician-approved treatment protocol may apply to you, so I need a few details to check "
                "whether a prescription draft can be prepared.")
    return ""


# ---------------------------------------------------------------- assessment

def _matches(pattern: dict, present: set[str]) -> bool:
    if pattern.get("requires_all") and not set(pattern["requires_all"]) <= present:
        return False
    for group in pattern.get("requires_any") or []:
        if not set(group) & present:
            return False
    if pattern.get("excludes_any") and set(pattern["excludes_any"]) & present:
        return False
    return True


def onset_days(onset: str | None) -> int | None:
    """Approximate number of days since onset, from the patient's own wording."""
    if not onset or onset == "not sure":
        return None
    text = onset.lower()
    if re.search(r"\b(?:today|this (?:morning|afternoon|evening)|tonight|hours?|minutes?)\b", text):
        return 0
    if re.search(r"\b(?:yesterday|last night)\b", text):
        return 1
    if re.search(r"\blast week\b", text):
        return 7
    match = re.search(r"(\d+|a few|a couple of|couple of|several|one|two|three|four|five|six|seven|eight|nine|"
                      r"ten|an|a)\s+(days?|weeks?|months?)", text)
    if match:
        count = int(match.group(1)) if match.group(1).isdigit() else _NUMBER_WORDS.get(match.group(1), 1)
        unit = match.group(2)
        return count * (30 if unit.startswith("month") else 7 if unit.startswith("week") else 1)
    return None


def _feature_state(record: dict, key: str) -> str:
    entry = record["symptoms"].get(key) or {}
    status = entry.get("status")
    if status == "present":
        return "present"
    if status in ("denied", "resolved"):
        return "absent"
    return "unknown"


def _evidence_item_holds(item: dict, record: dict, days: int | None) -> bool | None:
    """True / False, or None when the information is not known."""
    if "onset_within_days" in item:
        return None if days is None else days <= item["onset_within_days"]
    if "onset_over_days" in item:
        return None if days is None else days > item["onset_over_days"]
    states = [_feature_state(record, f) for f in item.get("features") or []]
    when = item.get("when", "any_present")
    if when == "any_present":
        return True if "present" in states else (False if all(s == "absent" for s in states) else None)
    if when == "all_absent":
        return True if all(s == "absent" for s in states) else (False if "present" in states else None)
    return None


def _pattern_evidence(pattern: dict, record: dict, days: int | None) -> dict:
    evidence = pattern.get("evidence") or {}
    supports = [item["text"] for item in evidence.get("for") or []
                if _evidence_item_holds(item, record, days)]
    against = [item["text"] for item in evidence.get("against") or []
               if _evidence_item_holds(item, record, days)]
    unknown = [item["text"] for item in evidence.get("unknown") or []
               if all(_feature_state(record, f) == "unknown" for f in item.get("features") or [])]
    return {"for": supports, "against": against, "unknown": unknown,
            "needs_examination": list(evidence.get("needs_examination") or []),
            "min_support": evidence.get("min_support", 0)}


def signature(state: dict, record: dict) -> str:
    data = json.dumps({"s": symptom_tracker.compact(record), "p": state["profile"],
                       "f": state["findings"], "w": state.get("warnings"), **({"l": state["learned"]} if state.get("learned") else {})}, sort_keys=True, default=str)
    return hashlib.sha1(data.encode("utf-8")).hexdigest()[:12]


def _main_days(record: dict, keys: list[str]) -> int | None:
    values = [onset_days(record["symptoms"][k].get("onset")) for k in keys]
    values = [v for v in values if v is not None]
    return max(values) if values else None


def assess(state: dict, record: dict, *, preliminary: bool = False) -> dict:
    """Structured assessment from the record, profile, warning signs and clinical rules.

    Possible explanations come only from the knowledge base. Each carries the
    reported features that support it, those that count against it, and what is
    still unknown. When nothing in the knowledge base fits, the limitation is
    stated plainly instead of inventing a cause.
    """
    profile = state["profile"]
    symptoms = record["symptoms"]
    present_list = _active(record)
    present = set(present_list)
    data = ck.rules()
    days = _main_days(record, present_list)

    patterns = []
    for pattern in data.get("patterns") or []:
        if not _matches(pattern, present):
            continue
        evidence = _pattern_evidence(pattern, record, days)
        if len(evidence["for"]) < evidence["min_support"]:
            continue
        patterns.append({"id": pattern["id"], "label": pattern["label"], "explanation": pattern["explanation"],
                         "evaluation": pattern["evaluation"], "source": pattern.get("source", ""),
                         "clinician_decision": bool(pattern.get("clinician_decision")),
                         "why": evidence["for"], "against": evidence["against"], "unknown": evidence["unknown"],
                         "needs_examination": evidence["needs_examination"],
                         "warning_signs": list(pattern.get("warning_signs") or [])})

    # --- what we know, by kind
    findings = []
    # Symptoms and denials are already summarized in symptom_lines; keep this list
    # for additional measured or volunteered facts instead of repeating them.
    temp = state["findings"].get("temperature")
    if temp and temp.get("measured"):
        findings.append(f"Highest measured temperature: {temp['text']}.")
    elif temp:
        findings.append("Temperature has not been measured with a thermometer.")
    hydration = (state["findings"].get("hydration") or {}).get("answer")
    if hydration in ("yes", "no"):
        findings.append("Drinking and passing urine normally." if hydration == "yes"
                        else "Difficulty keeping fluids down or passing urine.")
    location = state["findings"].get("pain_location") or {}
    if location.get("text"):
        findings.append(f"Pain location (your words): {location['text']}.")
    trigger = (state["findings"].get("rash_trigger") or {}).get("answer")
    if trigger in ("yes", "no"):
        findings.append("The rash started after a new medicine or product." if trigger == "yes"
                        else "No new medicine or product before the rash.")
    findings.extend(state["notes"])

    warnings_view = warning_signs.summary(state)
    corrections = list(state.get("corrections") or [])

    # --- what to watch for
    watch: list[str] = []
    for pattern in patterns:
        watch.extend(pattern["warning_signs"])
    if not watch:
        watch.extend(data.get("general_warning_signs") or [])
    seen, deduped = set(), []
    for item in watch:
        key = " ".join(re.findall(r"[a-z]+", item.lower())[:2])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    watch = deduped[:8]

    # --- duration and course
    see_doctor_soon = []
    for pid, keys in consultation_questions.active_pathways(record):
        spec = consultation_questions.pathways().get(pid) or {}
        pdays = _main_days(record, keys)
        for rule in spec.get("duration_rules") or []:
            if pdays is not None and pdays > rule["over_days"]:
                see_doctor_soon.append(rule["text"])

    exposed = (state["findings"].get("exposure") or {}).get("answer") == "mosquitoes"
    if exposed:
        findings.append("Many mosquitoes where you live, which can spread dengue and malaria.")
    fever_days = _main_days(record, [k for k in present_list if k in ("fever", "flu-like illness")])
    to_test = [p for p in data.get("patterns") or [] if p.get("test_after_days")
               and p["id"] in {m["id"] for m in patterns}
               and (exposed or (fever_days or 0) > p["test_after_days"])]
    if to_test:
        names = " and ".join(p["label"].split(",")[0].replace("Dengue fever", "dengue").replace("Malaria", "malaria")
                             for p in to_test)
        see_doctor_soon.append(f"{names} can only be ruled out with a blood test")

    # --- what is still unknown and the limits of this assessment
    unknown = []
    if not temp and present & {"fever", "flu-like illness", "chills"}:
        unknown.append("Your measured temperature")
    missing_onset = [symptoms[k]["label"] for k in present_list if not symptoms[k].get("onset")]
    if missing_onset:
        unknown.append("When these started: " + ", ".join(missing_onset))
    for pattern in patterns:
        for item in pattern["unknown"]:
            unknown.append(item[:1].upper() + item[1:])
        unknown.extend(pattern["needs_examination"])
    for label in warnings_view["unclear"]:
        unknown.append(f"Whether you have {label}")
    unknown.append("A physical examination and any tests a doctor may need")
    unknown = list(dict.fromkeys(unknown))

    limitations = []
    if not patterns and present:
        names = ", ".join(symptoms[k]["label"] for k in present_list)
        limitations.append(f"My clinical knowledge base has no reliable pattern for {names}, so I can't "
                           "suggest possible causes without guessing. A doctor needs to assess you in person.")
    if preliminary:
        limitations.append("This is preliminary: I still have questions, so it may change.")

    see_doctor_today = []
    if temp and temp.get("measured") and temp["c"] >= (data.get("temperature") or {}).get("high_c", 39.4):
        see_doctor_today.append("your temperature is high")
    worse = [symptoms[k]["label"] for k in present_list if symptoms[k].get("progression") == "worse"]
    severe = [symptoms[k]["label"] for k in present_list if symptoms[k].get("severity") in
              ("severe", "8/10", "9/10", "10/10")]
    if worse:
        see_doctor_today.append("your symptoms are getting worse")
    if severe:
        see_doctor_today.append("a symptom feels severe")
    if hydration == "no":
        see_doctor_today.append("you may be getting dehydrated")
    for cid in warning_signs.active(state):
        if warning_signs.urgency(cid) == warning_signs.URGENT:
            see_doctor_today.append(f"you reported {warning_signs.short(cid)}")
    for cid in warning_signs.unclear(state):
        if warning_signs.clarification_count(state, cid) > 0:
            see_doctor_today.append(f"I couldn't rule out {warning_signs.short(cid)}")
    if patient_profile.is_minor(profile):
        see_doctor_today.append("you are under 18, so a parent or guardian should be involved")

    return {
        "preliminary": preliminary,
        "symptom_lines": symptom_tracker.summary_lines(record),
        "findings": findings,
        "patterns": patterns,
        "warning_state": warnings_view,
        "corrections": corrections,
        "emergency": [warning_signs.label(c) for c in warning_signs.active_emergency(state)],
        "warning_signs": watch,
        "unknown": unknown,
        "limitations": limitations,
        "see_doctor_today": see_doctor_today,
        "see_doctor_soon": see_doctor_soon,
        "review_status": (data.get("meta") or {}).get("review_status", ""),
    }


def _duration_phrase(onset: str) -> str:
    if onset.endswith("ago") or onset.startswith(("yesterday", "today", "this ", "on ")):
        return f"started {onset}"
    if re.match(r"(?:\d|an? |one|two|three|four|five|six|seven|several|a few|a couple|the past|the last)", onset):
        return f"for {onset}"
    return f"since {onset}"


def reasoning_facts(state: dict, record: dict) -> list[str]:
    """The patient's recorded facts as short strings. The AI evidence review may cite only these."""
    symptoms = record["symptoms"]
    facts = [symptom_tracker.describe(record, k) for k in symptoms if symptoms[k]["status"] == "present"]
    facts += [f"no {symptoms[k]['label']}" for k in symptoms if symptoms[k]["status"] == "denied"]
    facts += [f"possibly {symptoms[k]['label']}" for k in symptoms if symptoms[k]["status"] == "possible"]
    temp = state["findings"].get("temperature")
    if temp and temp.get("measured"):
        facts.append(f"measured temperature {temp['text']}")
    if (state["findings"].get("exposure") or {}).get("answer") == "mosquitoes":
        facts.append("many mosquitoes where the patient lives")
    view = warning_signs.summary(state)
    facts += [f"warning sign checked and absent: {w}" for w in view["ruled_out"]]
    facts += [f"warning sign unclear: {w}" for w in view["unclear"]]
    facts += [f"warning sign present: {w}" for w in view["active"]]
    profile = state["profile"]
    for field, name in (("illness_medicines", "medicines taken for this illness"), ("allergies", "allergies"),
                        ("regular_medicines", "regular medicines"), ("conditions", "long-term conditions")):
        status = profile[field]["status"]
        if status != patient_profile.UNKNOWN or profile[field]["items"]:
            facts.append(f"{name}: " + patient_profile.describe_list(profile, field, "none"))
    if profile.get("age") is not None:
        facts.append(f"age {profile['age']}")
    facts += [f"asked \"{item['q']}\", answered: {item['answer']}" for item in state["learned"].values()]
    return facts


def next_action_level(assessment: dict, plan: dict | None = None) -> str:
    """The deterministic engine's recommended next step, on the AI review's scale."""
    if assessment.get("emergency"):
        return "emergency"
    if assessment.get("see_doctor_today"):
        return "see_doctor_today"
    if assessment.get("see_doctor_soon"):
        return "see_doctor_soon"
    if "patterns" in assessment and not assessment["patterns"]:
        return "see_doctor_soon"           # nothing in the rules fits: never "self-care is enough"
    if plan and plan.get("medicines"):
        return "pharmacist"
    return "self_care"


def snapshot(state: dict, record: dict) -> dict:
    """The consultation's clinical state, separated by kind of information."""
    profile = state["profile"]
    symptoms = record["symptoms"]
    reported = [symptom_tracker.describe(record, k) for k in symptoms if symptoms[k]["status"] in ("present", "possible")]
    measured = []
    temp = state["findings"].get("temperature")
    if temp and temp.get("measured"):
        measured.append(f"temperature {temp['text']}")
    unknown = []
    for field in ("allergies", "conditions", "regular_medicines", "illness_medicines"):
        if profile[field]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE) and not profile[field]["items"]:
            unknown.append(field.replace("_", " ") + (" (patient not sure)" if profile[field]["status"] ==
                                                      patient_profile.NOT_SURE else ""))
    if profile.get("age") is None:
        unknown.append("age")
    if not patient_profile.pregnancy_known(profile):
        unknown.append("pregnancy status (asked only if it matters)")
    view = warning_signs.summary(state)
    return {
        "patient_reported": reported,
        "denied": [symptoms[k]["label"] for k in symptoms if symptoms[k]["status"] == "denied"],
        "measured": measured,
        "unknown": unknown,
        "contradictory": [c["text"] for c in state.get("contradictions") or [] if not c.get("resolved")],
        "corrected": list(state.get("corrections") or []),
        "active_warning_signs": view["active"],
        "ruled_out_warning_signs": view["ruled_out"],
        "resolved_warning_signs": view["resolved"],
        "pending_clarification": view["unclear"],
    }


# ---------------------------------------------------------------- treatment plan

def _conditional_cautions(ingredient_key: str, profile: dict) -> list[str]:
    """General cautions for facts we have not asked about (they are not needed for
    general information, but the patient should know when they matter)."""
    spec = ck.ingredient(ingredient_key)
    cautions = spec.get("condition_cautions") or {}
    ask_first = []
    if profile["conditions"]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE):
        names = [c for c in cautions if c not in ("pregnancy", "regular alcohol use")]
        if names:
            ask_first.append("have " + _natural(names).replace(" or ", ", or "))
        if "regular alcohol use" in cautions:
            ask_first.append("drink alcohol regularly")
    if profile["regular_medicines"]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE):
        mine = {f"class:{c}" for c in ck.classes_of(ingredient_key)} | {ingredient_key}
        others = []
        for rule in ck.medicines().get("interactions") or []:
            for side, other in ((rule["a"], rule["b"]), (rule["b"], rule["a"])):
                if side in mine and other.startswith("class:") and other not in mine:
                    others.append(ck.class_label(other[6:]).lower())
        if others:
            ask_first.append("take " + _natural(list(dict.fromkeys(others))).replace(" or ", ", or ")
                             + " regularly")
    if "pregnancy" in cautions and not patient_profile.pregnancy_known(profile):
        ask_first.append("are pregnant or breastfeeding")
    if not ask_first:
        return []
    return ["Ask a pharmacist or doctor before using it if you " + "; or if you ".join(ask_first) + "."]


def plan(state: dict, assessment: dict, record: dict | None = None, emergency_signals=()) -> dict:
    """Treatment information in five parts.

    A self_care           general self-care (protocol, verified sources)
    B medicines           non-prescription information: what each medicine is for, no doses
      pharmacy_information other pharmacy products from the protocol
    C medicine safety     this patient's checks and the cautions that still apply
    D clinician           when and why to see a clinician, and decisions only a clinician makes
    E rx / rx_explanation prescription preparation and the actual reason when there is none
    """
    profile = state["profile"]
    pattern_ids = [p["id"] for p in assessment["patterns"]]
    protocol = ck.protocol_for(pattern_ids)
    emergency = bool(assessment.get("emergency")) or bool(emergency_signals)
    result = {"protocol": None, "self_care": [], "supportive_care": [], "pharmacy_information": [],
              "medicines": [], "rx": None, "rx_explanation": None, "prescription_blocked": [],
              "not_recommended": [], "follow_up": [], "clinician_decisions": [], "conditional_advice": [],
              "minor": patient_profile.is_minor(profile), "sources": [], "emergency": emergency,
              "adult_information": False, "allergy_status": profile["allergies"]["status"]}
    if protocol is not None:
        result["protocol"] = {"id": protocol["id"], "title": protocol["title"]}
        result["not_recommended"] = list(protocol.get("not_recommended") or [])
        result["follow_up"] = list(protocol.get("follow_up") or [])
        result["sources"] = list(protocol.get("sources") or [])
        if not emergency:
            result["self_care"] = list(protocol.get("supportive_care") or [])
            result["supportive_care"] = result["self_care"]
            result["pharmacy_information"] = list(protocol.get("pharmacy_information") or [])
            result["adult_information"] = (protocol.get("eligibility") or {}).get("min_age_years") == 18
            for option in protocol.get("medicine_options") or []:
                spec = ck.ingredient(option["ingredient"])
                if not spec:
                    continue
                review = ck.check_ingredient(option["ingredient"], profile, pattern_ids)
                result["medicines"].append({
                    "ingredient": option["ingredient"],
                    "name": ck.generic_name(option["ingredient"]),
                    "purpose": option.get("purpose", ""),
                    "status": review["status"],
                    "notes": review["notes"],
                    "cautions": _conditional_cautions(option["ingredient"], profile),
                    "warnings": list(spec.get("warnings") or []),
                    "sources": list(spec.get("sources") or []),
                    # presentation only: a real product photo and page for this ingredient
                    "example": product_examples.example_for(option["ingredient"]),
                })
    if record is None:
        record = {"symptoms": {}}
    for pattern in assessment["patterns"]:
        if pattern.get("clinician_decision"):
            result["clinician_decisions"].append(f"{pattern['label']}: {pattern['evaluation']}")
    for pid, _keys in consultation_questions.active_pathways(record):
        result["conditional_advice"].extend((consultation_questions.pathways().get(pid) or {}).get("conditional_advice")
                                            or [])
    decision = prescription_engine.evaluate(state, record, assessment, emergency_signals)
    result["rx"] = decision
    result["rx_explanation"] = prescription_engine.explain(decision)
    result["prescription_blocked"] = [b["text"] for b in decision["blockers"]]
    return result


# ---------------------------------------------------------------- medicines for any condition
# The clinical rules list medicines only for the conditions they have a reviewed protocol for. For
# every other possible condition the AI model names the medicines a general physician would usually
# consider (ai_reasoning.suggest_medicines); this step decides, from the patient's own answers and the
# medicine database, whether and how each one is shown. The AI cannot override it.

_RX_MARKERS = re.compile(
    r"antibiotic|amoxi|azithro|cipro|levoflox|ofloxacin|moxiflox|cef|doxycyc|metronidazole|clarithro|"
    r"erythro|tetracyc|nitrofurantoin|cotrimoxazole|sulfamethox|clindamycin|tobramycin|gentamicin|"
    r"chloramphenicol|fusidic|mupirocin|neomycin|polymyxin|steroid|predniso|dexameth|betameth|"
    r"hydrocortisone|clobetasol|insulin|metformin|glimepiride|tramadol|codeine|benzodiazep|diazepam|"
    r"alprazolam|zolpidem|antidepress|sertraline|fluoxetine|amlodipine|losartan|warfarin|antiviral|"
    r"tretinoin|clavul|montelukast|tranexamic|prochlorperazine|ondansetron|salbutamol|"
    r"quine|artem|artesun|lumefantrine|proguanil|ivermectin|albendazole|mebendazole|"
    r"acyclovir|oseltamivir|fluconazole|terbinafine tablet|isotretinoin", re.IGNORECASE)
_NSAID_LIKE = re.compile(r"profen|fenac|aspirin|naproxen|mefenamic|ketorolac|piroxicam|meloxicam|celecoxib|"
                         r"etoricoxib|nimesulide|indomethacin|nsaid", re.IGNORECASE)
# Products a language model has offered as "medicines" that treat nothing the patient has.
_NOT_A_TREATMENT = re.compile(r"hom(?:o)?eopath|oscillococc|insecticid|pesticid|repellent|\bdeet\b|vaccine|"
                              r"mosquito|citronella", re.IGNORECASE)
_PARASITE_ONLY = re.compile(r"permethrin|pyrethr|benzyl benzoate|lindane|malathion", re.IGNORECASE)
_RETINOID = re.compile(r"retino|adapalene|tazarotene", re.IGNORECASE)
_GENERAL_PAINKILLER = re.compile(r"paracetamol|acetaminophen|ibuprofen|aspirin", re.IGNORECASE)
_RX_NOTE = "Prescription-only: a doctor must decide whether it is needed."


def _known_ingredient(option: dict) -> str | None:
    for text in [option["ingredient"]] + list(option.get("brands") or []):
        found = ck.find_medicines(text, fuzzy=False)
        keys = {i for med in found for i in med["ingredients"]}
        if len(keys) == 1:
            return next(iter(keys))
    return None


def _example_for(key: str | None, option: dict) -> dict | None:
    if key and product_examples.example_for(key) and str(option.get("form") or "").lower() not in ("gel", "cream"):
        return product_examples.example_for(key)
    verified = product_examples.photo_for(option["ingredient"], option.get("form")) \
        or (product_examples.photo_for(ck.short_name(key), option.get("form")) if key else None)
    if verified:
        return verified
    names = list(option.get("brands") or [])
    if key:
        names += [b for b, ings in (ck.medicines().get("brands") or {}).items() if ings == [key]]
        names.append(ck.short_name(key))
    names.append(option["ingredient"])
    forms = [option["form"]] if option.get("form") else ["tablets", "capsules"]
    example = product_examples.find_catalogue_product(names, key, forms=forms)
    return None if product_examples.wrong_route(example, option.get("form")) else example


def add_ai_medicines(plan: dict, suggestions: dict, profile: dict, pattern_ids: list[str], told: str = "",
                     origin: str = "ai") -> None:
    """Add the AI's medicine suggestions to ``plan["medicines"]`` after the relevance and safety checks. ``told``: the
    patient's own words or recorded symptoms, so that a medicine for another problem is left out. ``origin``: "ai", or
    "guide" for the medicines of condition_medicines, which pass the same checks."""
    plan["told"] = told
    if plan.get("emergency") or (suggestions or {}).get("status") != "validated":
        return
    nsaid_caution = any(c.get("class") == "nsaid" for p in (ck.rules().get("patterns") or [])
                        if p["id"] in pattern_ids for c in p.get("medicine_cautions") or [])
    allergies = [str(a).lower() for a in (profile.get("allergies") or {}).get("items") or []]
    seen = {m.get("ingredient") or m["name"].lower() for m in plan["medicines"]}
    pregnancy_note = None
    if profile.get("pregnancy") in ("pregnant", "not_sure") or profile.get("breastfeeding") == "yes":
        pregnancy_note = "You may be pregnant or breastfeeding: a doctor or pharmacist must confirm it is safe first."
    # The medicine for the illness itself comes before a general painkiller.
    for option in sorted(suggestions.get("options") or [], key=lambda o: bool(_GENERAL_PAINKILLER.search(o["ingredient"]))):
        described = " ".join([option["ingredient"]] + list(option.get("brands") or []))
        if not option.get("requested") and not medicine_fit.fits(option, told):
            continue
        # A medicine the patient asked to see by name ("requested") is shown whatever it treats.
        if not option.get("requested") and (_NOT_A_TREATMENT.search(described) or (
                _PARASITE_ONLY.search(described)
                and not re.search(r"scabies|lice|mite", option["condition"], re.IGNORECASE))):
            continue
        key = _known_ingredient(option)
        ident = key or option["ingredient"].lower()
        if ident in seen:
            continue
        seen.add(ident)
        purpose = f"{option['condition']}: {option['purpose']}" if option.get("purpose") else option["condition"]
        if key:
            spec = ck.ingredient(key)
            review = ck.check_ingredient(key, profile, pattern_ids)
            notes = [n for n in review["notes"] if n != _RX_NOTE]
            status = review["status"]
            if spec.get("prescription_only"):
                hard = (ck.allergy_conflict(key, allergies)
                        or (spec.get("min_age_years") and profile.get("age") is not None
                            and profile["age"] < spec["min_age_years"])
                        or (nsaid_caution and "nsaid" in ck.classes_of(key)))
                status = "avoid" if hard else "prescription"
            name, warnings, sources = ck.generic_name(key), list(spec.get("warnings") or []), \
                list(spec.get("sources") or [])
        else:
            text = " ".join([option["ingredient"]] + list(option.get("brands") or [])).lower()
            notes, warnings, sources = [], [], []
            conflict = next((a for a in allergies if len(a) > 2 and a in text), None)
            if conflict:
                status = "avoid"
                notes.append(f"Not suitable: you reported an allergy to {conflict}.")
            elif nsaid_caution and _NSAID_LIKE.search(text):
                status = "avoid"
                notes.append("Until dengue has been ruled out, NSAID painkillers should be avoided because they "
                             "can increase bleeding risk.")
            elif option.get("prescription_only") or _RX_MARKERS.search(text):
                status = "prescription"
            else:
                status = "unverified"
                notes.append("This medicine is not in my verified medicine list, so I could not check it "
                             "against your allergies, age and other medicines.")
            if status != "avoid" and (profile.get("allergies") or {}).get("status") in (None, "unknown", "not_sure"):
                notes.append("Your allergy status is not confirmed; tell the pharmacist about any allergies first.")
            name = option["ingredient"][:1].upper() + option["ingredient"][1:]
        if option.get("ask_first") and status != "avoid":
            notes.insert(0, f"Ask a doctor or pharmacist first if {option['ask_first']}.")
        if status == "prescription":
            notes.insert(0, "Prescription only: a doctor decides whether you need it and sets the dose.")
        if _RETINOID.search(described) and status != "avoid":
            if pregnancy_note:
                status = "avoid"
            notes.append("Not for use in pregnancy, when trying to become pregnant or while breastfeeding, unless a "
                         "doctor advises it.")
        if pregnancy_note and status != "avoid":
            notes.append(pregnancy_note)
        if patient_profile.is_minor(profile) and status != "avoid":
            notes.append("Children need a pharmacist's or doctor's advice on the right product and amount.")
        plan["medicines"].append({
            "ingredient": key, "name": name, "purpose": purpose, "status": status,
            "notes": list(dict.fromkeys(notes)), "cautions": [], "warnings": warnings, "sources": sources + [s for s in [option.get("source")] if s],
            "example": _example_for(key, option), "source": origin, "condition": option["condition"],
        })
    if origin == "ai":
        plan["ai_medicines"] = True


def add_guide_medicines(plan: dict, entries: list[dict], profile: dict, pattern_ids: list[str], told: str) -> None:
    """Medicines for the illness the patient described (condition_medicines). They come first; a protocol medicine that
    does not belong to that illness makes room, unless it is on the card to say that it must be avoided or was taken."""
    from app.clinical import condition_medicines

    options = condition_medicines.options_for(entries, told, profile, pattern_ids)
    if not options or plan.get("emergency"):
        return
    keys = [_known_ingredient(o) or o["ingredient"].lower() for o in options]
    protocol = list(plan["medicines"])
    if not (plan.get("rx") or {}).get("eligible"):     # a prescription draft uses the whole reviewed protocol
        protocol = [m for m in protocol if m["ingredient"] in keys or m["status"] in ("avoid", "already_taken")]
    purposes = {key: option["purpose"] for key, option in zip(keys, options)}
    plan["medicines"] = [{**m, "purpose": purposes.get(m["ingredient"], m.get("purpose", ""))} for m in protocol]
    add_ai_medicines(plan, {"status": "validated", "options": options}, profile, pattern_ids, told=told, origin="guide")
    order = {key: place for place, key in enumerate(keys)}
    plan["medicines"].sort(key=lambda m: order.get(m.get("ingredient") or m["name"].lower(), len(order)))


def fill_product_examples(plan: dict) -> None:
    """A real product photo for protocol medicines outside the hand-made product map."""
    for med in plan.get("medicines") or []:
        if not med.get("example") and med.get("ingredient"):
            med["example"] = _example_for(med["ingredient"], {"ingredient": ck.short_name(med["ingredient"]),
                                                              "brands": [], "form": None})
