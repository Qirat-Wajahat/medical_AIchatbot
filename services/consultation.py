"""Consultation manager: the general-physician workflow on top of the symptom record.

Stages (``state["stage"]``):
    listening   the patient describes their complaints; Anna acknowledges and
                invites more before asking questions
    questions   red flags, symptom details and focused questions for the complaint
    profile     age, allergies, conditions, regular medicines, medicines taken
    assessed    a structured assessment and care plan has been given

The symptom record (services/symptom_tracker.py) keeps the symptoms; this module
keeps the patient profile, the answers to focused questions and the outcome.
Every clinical statement is assembled from data/clinical/*.json through
services/clinical_knowledge.py. No language model is involved here.
"""

from __future__ import annotations

import hashlib
import json
import re

from services import clinical_knowledge as ck
from services import patient_profile
from services import symptom_tracker

LISTEN_QUESTION = ("Is there anything else you'd like to tell me about your symptoms before I ask "
                   "a few questions?")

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
_FINISHED = re.compile(r"^(?:no|nope|nothing|nothing else|that's (?:all|it)|that is (?:all|it)|thats all|"
                       r"no(?:,)? that's (?:all|it)|that's everything|only (?:these|this)|just (?:these|this))\b")
_TEMPERATURE = re.compile(r"(?P<v>\d{2,3}(?:\.\d)?)\s*(?:°|degrees?|deg)?\s*(?P<u>c|f|celsius|fahrenheit)?\b")
_NOT_MEASURED = re.compile(r"\b(?:no|not|didn't|did not|haven't|have not|don't|do not)\b.{0,25}"
                           r"\b(?:check|checked|measure|measured|thermometer|take it|taken it)\b|"
                           r"\bno thermometer\b|^no\b|\bnot measured\b")


# ---------------------------------------------------------------- state

def new_state() -> dict:
    return {"stage": "listening", "profile": patient_profile.new_profile(), "findings": {},
            "notes": [], "assessed": None, "turn_of_assessment": None}


def ensure(value) -> dict:
    state = value if isinstance(value, dict) else new_state()
    for key, default in new_state().items():
        state.setdefault(key, default)
    state["profile"] = patient_profile.ensure(state.get("profile"))
    if not isinstance(state.get("findings"), dict):
        state["findings"] = {}
    return state


def wants_assessment(text: str) -> bool:
    return bool(_ASSESSMENT_REQUEST.search((text or "").lower()))


def wants_plan(text: str) -> bool:
    return bool(_PLAN_REQUEST.search((text or "").lower()))


def answers_pending(state: dict, record: dict, text: str, raw: str) -> bool:
    """True when ``text`` reads as an answer to a consultation question we asked."""
    pending = record.get("pending") or {}
    if pending.get("kind") not in ("profile", "focus"):
        return False
    if patient_profile.is_question(text):
        return False
    probe = patient_profile.ensure(json.loads(json.dumps(state["profile"])))
    if patient_profile.parse(text, probe, pending, raw=raw):
        return True
    if pending.get("kind") == "focus":
        return True          # short replies such as "38.5", "no", "a little" answer the question
    return bool(re.match(r"^(?:yes|yeah|yep|no|nope|none|nothing|not sure|skip|i don't know|n/?a)\b",
                         text.strip().lower()))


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


def update(state: dict, record: dict, text: str, raw: str, pending: dict | None,
           yes: bool, no: bool, statuses_before: dict) -> dict:
    """Apply one message to the consultation. Returns
    {"acks": [str], "notes": [str], "urgent": str | None, "follow_up": dict | None}."""
    out = {"acks": [], "notes": [], "urgent": None, "follow_up": None}
    profile = state["profile"]
    pending = pending or {}
    thresholds = ck.rules().get("temperature") or {}

    # 1) profile facts (answers to profile questions and volunteered facts)
    for change in patient_profile.parse(text, profile, pending, raw=raw):
        kind = change["type"]
        if kind == "age":
            if change.get("previous") is not None:
                out["acks"].append(f"Thanks, I've corrected your age to {change['value']}.")
            else:
                out["acks"].append(f"Thank you, I've noted your age as {profile['age_text']}.")
        elif kind == "age_conflict":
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
                out["notes"].append(f"Earlier you said you had no allergies; I've now recorded an "
                                    f"allergy to {change['value']}. Please correct me if that's wrong.")
            else:
                out["acks"].append(f"I've noted your allergy to {change['value']}.")
        elif kind == "allergy_contradiction":
            out["notes"].append(
                f"Earlier you mentioned an allergy to {', '.join(change['items'])}, so I've kept it on "
                "record. If that was a mistake, tell me which allergy to remove.")
        elif kind == "allergies_none":
            out["acks"].append("Okay, no known allergies.")
        elif kind == "allergies_not_sure":
            out["acks"].append("That's okay. I'll treat your allergy status as unknown, not as none.")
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
            if change["value"] == "pregnant":
                out["acks"].append("Thank you for telling me you're pregnant. I'll take that into account.")
            elif change["value"] == "breastfeeding":
                out["acks"].append("Thank you, I've noted that you are breastfeeding.")
        elif kind == "name":
            out["acks"].append(f"Thank you, {change['value'].split()[0]}.")
        elif kind == "weight":
            out["acks"].append(f"I've noted your weight as {change['value']:g} kg.")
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
    if pending.get("id") == "focus:temperature" or re.search(r"\b(?:temp|temperature|fever|reading)|°", raw_lower):
        # The raw message keeps decimals ("38.5"); the typo-normalised text splits them.
        reading = _parse_temperature(raw_lower)
        if reading:
            state["findings"]["temperature"] = {"measured": True, **reading}
            out["acks"].append(f"I've noted a temperature of {reading['text']}.")
            if reading["c"] >= thresholds.get("high_c", 39.4):
                out["notes"].append(
                    f"A temperature of {reading['text']} is high. Please contact a doctor today, and "
                    "sooner if you also have any warning signs.")
        elif pending.get("id") == "focus:temperature" and _NOT_MEASURED.search(text):
            state["findings"]["temperature"] = {"measured": False}
            out["acks"].append("Okay. If you can, measure it with a thermometer; the reading helps a "
                               "doctor judge how high the fever is.")

    # 3) other focused questions
    if pending.get("kind") == "focus" and pending.get("id") != "focus:temperature":
        spec = _focus_spec(pending["id"].split(":", 1)[1])
        if spec:
            answer = "yes" if yes else "no" if no else None
            if spec["type"] == "symptom":
                key = spec["symptom"]
                entry = record["symptoms"].get(key)
                if answer and not (entry and entry.get("updated_turn") == record.get("turn")):
                    change = symptom_tracker.add_symptom(record, key, "present" if yes else "denied")
                    if change:
                        label = symptom_tracker.label(record, key)
                        out["acks"].append(f"I've added {label}." if yes else f"Okay, no {label}.")
            elif answer:
                state["findings"][spec["id"]] = {"answer": answer}
                if spec["type"] == "red_flag" and answer == spec.get("urgent_on"):
                    out["urgent"] = spec["urgent_text"]
                elif spec["type"] == "flag" and answer == spec.get("concern_on"):
                    out["notes"].append(spec["concern_text"])
            else:
                state["findings"][spec["id"]] = {"answer": "unclear", "text": raw[:120]}

    # 4) contradictions in symptom status (no "actually" or "gone now" wording)
    for key, before in (statuses_before or {}).items():
        entry = record["symptoms"].get(key)
        if not entry or entry["status"] == before:
            continue
        if before == "denied" and entry["status"] == "present":
            note = (f"Earlier you told me you didn't have {entry['label']}; I've now recorded it as "
                    "present. Please correct me if that's not right.")
            out["notes"].append(note)
        elif before == "present" and entry["status"] == "denied":
            out["notes"].append(f"Earlier you mentioned {entry['label']}; I've now recorded that you "
                                "don't have it. Please correct me if that's not right.")

    if state["stage"] == "listening" and pending.get("kind") == "other_symptoms":
        state["stage"] = "questions"
    return out


# ---------------------------------------------------------------- questions

def _focus_spec(qid: str) -> dict | None:
    return next((q for q in ck.rules().get("focused_questions") or [] if q["id"] == qid), None)


def _applies(spec: dict, present: set[str]) -> bool:
    if spec.get("when_all") and not set(spec["when_all"]) <= present:
        return False
    if spec.get("when_any") and not set(spec["when_any"]) & present:
        return False
    if spec.get("when_none") and set(spec["when_none"]) & present:
        return False
    return True


def _focus_questions(state: dict, record: dict) -> list[dict]:
    present = set(_active(record))
    asked = set(record.get("asked") or [])
    limit = ck.rules().get("max_focused_questions", 4)
    used = sum(1 for qid in asked if qid.startswith("focus:"))
    questions = []
    for spec in ck.rules().get("focused_questions") or []:
        qid = f"focus:{spec['id']}"
        if qid in asked or not _applies(spec, present):
            continue
        if spec["type"] == "symptom" and spec["symptom"] in record["symptoms"]:
            continue
        if spec["id"] in state["findings"]:
            continue
        questions.append({"id": qid, "kind": "focus", "symptoms": [], "text": spec["text"]})
    critical = [q for q in questions if _focus_spec(q["id"][6:])["type"] == "red_flag"]
    others = [q for q in questions if q not in critical]
    return critical + others[:max(0, limit - used)]


def _still_open(state: dict, record: dict, question: dict) -> bool:
    """True when the question we asked is still unanswered."""
    qid = question.get("id") or ""
    kind, _, target = qid.partition(":")
    profile = state["profile"]
    if kind == "profile":
        if target == "name":
            return not profile.get("name") and not profile.get("name_declined")
        if target in ("age", "confirm_age"):
            return profile.get("age") is None or bool(profile.get("age_conflict"))
        if target in ("conditions", "allergies", "regular_medicines", "illness_medicines"):
            return profile[target]["status"] == patient_profile.UNKNOWN
        if target == "pregnancy":
            return profile.get("pregnancy") is None
        return False
    entry = record["symptoms"].get(target)
    if kind in ("onset", "progression", "severity") and entry:
        return entry.get(kind) is None and entry.get("status") == "present"
    return False


def reopen_interrupted(state: dict, record: dict, pending: dict, changes: list[dict]) -> bool:
    """When the patient changes the subject instead of answering ("Actually the fever
    started two days ago" while we asked about the cough), the question stays open
    and may be asked once more later. Returns True when it was reopened."""
    qid = (pending or {}).get("id")
    if not qid or not _still_open(state, record, pending):
        return False
    elsewhere = any(change["type"] in ("added", "possible", "now_present", "onset", "progression",
                                       "severity", "resolved") for change in changes)
    reopened = state.setdefault("reopened", [])
    if not elsewhere or qid in reopened:
        return False
    reopened.append(qid)
    if qid in record.get("asked", []):
        record["asked"].remove(qid)
    return True


def _profile_questions(state: dict, record: dict) -> list[dict]:
    profile = state["profile"]
    asked = set(record.get("asked") or [])
    q = []

    def add(field, text):
        qid = f"profile:{field}"
        if qid not in asked:
            q.append({"id": qid, "kind": "profile", "field": field, "symptoms": [], "text": text})

    if profile["illness_medicines"]["status"] == patient_profile.UNKNOWN:
        add("illness_medicines", "Have you taken any medicine for these symptoms so far, and if so, "
                                 "which one and when?")
    if not profile.get("name") and not profile.get("name_declined"):
        add("name", "May I have your full name for your consultation summary?")
    if profile.get("age") is None:
        add("age", "How old are you?")
    if profile["allergies"]["status"] == patient_profile.UNKNOWN:
        add("allergies", "Do you have any allergies to medicines or anything else?")
    if profile["conditions"]["status"] == patient_profile.UNKNOWN:
        add("conditions", "Do you have any long-term medical conditions, such as diabetes, high blood "
                          "pressure, asthma, or kidney, liver, heart or stomach problems?")
    if profile["regular_medicines"]["status"] == patient_profile.UNKNOWN:
        add("regular_medicines", "Do you take any medicines regularly, including supplements?")
    age = profile.get("age")
    if (profile.get("pregnancy") is None and profile.get("sex") != "male"
            and (age is None or 12 <= age <= 55)):
        add("pregnancy", "If it applies to you, are you pregnant or breastfeeding? You can say "
                         "\"not applicable\".")
    return q


def next_question(state: dict, record: dict) -> dict | None:
    """The next consultation question once the symptom record has none of its own."""
    if not _active(record):
        return None
    for question in _focus_questions(state, record) + _profile_questions(state, record):
        return question
    return None


def lead_in(question: dict | None, record: dict, state: dict | None = None) -> str:
    """A short transition before the first profile question, or before a question
    the patient moved on from earlier."""
    if not question:
        return ""
    if state and question.get("id") in (state.get("reopened") or []):
        return "Coming back to my earlier question."
    if question.get("kind") != "profile":
        return ""
    if any(qid.startswith("profile:") for qid in record.get("asked") or []):
        return ""
    return "Thank you. Before I give you my assessment, I need a few details about you."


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


def signature(state: dict, record: dict) -> str:
    data = json.dumps({"s": symptom_tracker.compact(record), "p": state["profile"],
                       "f": state["findings"]}, sort_keys=True, default=str)
    return hashlib.sha1(data.encode("utf-8")).hexdigest()[:12]


def assess(state: dict, record: dict, *, preliminary: bool = False) -> dict:
    """Structured assessment from the record, profile and clinical rules."""
    profile = state["profile"]
    symptoms = record["symptoms"]
    present = set(_active(record))
    data = ck.rules()
    patterns = [p for p in data.get("patterns") or [] if _matches(p, present)]

    findings = []
    temp = state["findings"].get("temperature")
    if temp and temp.get("measured"):
        findings.append(f"Highest measured temperature: {temp['text']}.")
    elif temp:
        findings.append("Temperature has not been measured with a thermometer.")
    worse = [symptoms[k]["label"] for k in present if symptoms[k].get("progression") == "worse"]
    better = [symptoms[k]["label"] for k in present if symptoms[k].get("progression") == "better"]
    if worse:
        findings.append(f"Getting worse: {', '.join(worse)}.")
    if better:
        findings.append(f"Improving: {', '.join(better)}.")
    severe = [symptoms[k]["label"] for k in present if symptoms[k].get("severity") in
              ("severe", "8/10", "9/10", "10/10")]
    if severe:
        findings.append(f"Described as severe: {', '.join(severe)}.")
    cleared = sorted({symptoms[k]["label"] for k in symptoms if symptoms[k].get("warning") == "no"})
    if cleared:
        findings.append(f"No red-flag features reported when asked about {', '.join(cleared)}.")
    for spec in data.get("focused_questions") or []:
        answer = (state["findings"].get(spec["id"]) or {}).get("answer")
        if spec["type"] == "red_flag" and answer == "no":
            findings.append("No bleeding, unusual bruising or black stools reported.")
        if spec["id"] == "hydration" and answer:
            findings.append("Drinking and passing urine normally." if answer == "yes"
                            else "Difficulty keeping fluids down or passing urine.")
    meds = profile["illness_medicines"]["items"]
    if meds:
        findings.append("Medicines already taken: " + patient_profile.describe_list(profile, "illness_medicines")
                        + ".")
    findings.extend(state["notes"])

    warning_signs: list[str] = []
    for pattern in patterns:
        warning_signs.extend(pattern.get("warning_signs") or [])
    warning_signs.extend(data.get("general_warning_signs") or [])
    warning_signs = list(dict.fromkeys(warning_signs))[:8]

    unknown = []
    if not temp and present & {"fever", "flu-like illness", "chills"}:
        unknown.append("Your measured temperature")
    if profile.get("age") is None:
        unknown.append("Your age")
    for field, label in (("allergies", "Your allergies"), ("conditions", "Your long-term medical conditions"),
                         ("regular_medicines", "Your regular medicines"),
                         ("illness_medicines", "Medicines already taken for this illness")):
        if profile[field]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE) \
                and not profile[field]["items"]:
            unknown.append(label)
    missing_onset = [symptoms[k]["label"] for k in present if not symptoms[k].get("onset")]
    if missing_onset:
        unknown.append("When these started: " + ", ".join(missing_onset))
    unknown.append("A physical examination and any tests a doctor may need")

    see_doctor_today = []
    if temp and temp.get("measured") and temp["c"] >= (data.get("temperature") or {}).get("high_c", 39.4):
        see_doctor_today.append("your temperature is high")
    if worse:
        see_doctor_today.append("your symptoms are getting worse")
    if severe:
        see_doctor_today.append("a symptom feels severe")
    if (state["findings"].get("hydration") or {}).get("answer") == "no":
        see_doctor_today.append("you may be getting dehydrated")
    if patient_profile.is_minor(profile):
        see_doctor_today.append("you are under 18, so a parent or guardian should be involved")

    return {
        "preliminary": preliminary,
        "symptom_lines": symptom_tracker.summary_lines(record),
        "findings": findings,
        "patterns": [{"id": p["id"], "label": p["label"], "explanation": p["explanation"],
                      "evaluation": p["evaluation"], "source": p.get("source", "")} for p in patterns],
        "warning_signs": warning_signs,
        "unknown": unknown,
        "see_doctor_today": see_doctor_today,
        "review_status": (data.get("meta") or {}).get("review_status", ""),
    }


# ---------------------------------------------------------------- treatment plan

def plan(state: dict, assessment: dict) -> dict:
    """Treatment information from the matching protocol, checked against the profile."""
    profile = state["profile"]
    pattern_ids = [p["id"] for p in assessment["patterns"]]
    protocol = ck.protocol_for(pattern_ids)
    result = {"protocol": None, "supportive_care": [], "medicines": [], "prescription": None,
              "prescription_blocked": [], "not_recommended": [], "follow_up": [],
              "minor": patient_profile.is_minor(profile), "sources": []}
    if protocol is None:
        result["prescription_blocked"].append(
            "There is no treatment protocol in my knowledge base for this combination of symptoms, so I "
            "can't suggest specific treatment. Please see a doctor, who can examine you.")
        return result
    result["protocol"] = {"id": protocol["id"], "title": protocol["title"]}
    result["supportive_care"] = list(protocol.get("supportive_care") or [])
    result["not_recommended"] = list(protocol.get("not_recommended") or [])
    result["follow_up"] = list(protocol.get("follow_up") or [])
    result["sources"] = list(protocol.get("sources") or [])

    reviews = []
    for option in protocol.get("medicine_options") or []:
        review = ck.check_ingredient(option["ingredient"], profile, pattern_ids)
        spec = ck.ingredient(option["ingredient"])
        reviews.append((option, review))
        result["medicines"].append({
            "ingredient": option["ingredient"],
            "name": ck.generic_name(option["ingredient"]),
            "purpose": option.get("purpose", ""),
            "status": review["status"],
            "notes": review["notes"],
            "warnings": list(spec.get("warnings") or []),
            "sources": list(spec.get("sources") or []),
        })

    blocked = result["prescription_blocked"]
    if not ck.protocol_authorized(protocol):
        blocked.append("No qualified clinician has authorized a treatment protocol for this situation, "
                       "so I can't give a dose, frequency, timing or duration. A doctor or pharmacist "
                       "needs to decide these for you.")
    if result["minor"]:
        blocked.append("You are under 18, so medicine decisions must be made with a parent or guardian "
                       "and a doctor or pharmacist.")
    eligibility = protocol.get("eligibility") or {}
    age = profile.get("age")
    if age is None:
        blocked.append("Your age is not known.")
    elif eligibility.get("min_age_years") and age < eligibility["min_age_years"] and not result["minor"]:
        blocked.append("This protocol does not cover your age group.")
    if eligibility.get("exclude_pregnancy") and profile.get("pregnancy") in ("pregnant", "breastfeeding"):
        blocked.append("This protocol does not cover pregnancy or breastfeeding.")
    for field, label in (("allergies", "allergies"), ("regular_medicines", "regular medicines"),
                         ("illness_medicines", "medicines already taken")):
        if profile[field]["status"] in (patient_profile.UNKNOWN, patient_profile.NOT_SURE):
            blocked.append(f"Your {label} are not confirmed.")
    if assessment.get("see_doctor_today"):
        blocked.append("Your answers mean a doctor should see you first.")

    if not blocked:
        rows = []
        for option, review in reviews:
            if review["status"] != "option" or not ck.option_complete(option):
                continue
            auth = protocol["authorization"]
            rows.append({
                "medicine": ck.generic_name(option["ingredient"]),
                "purpose": option.get("purpose", ""),
                **{field: option[field] for field in ck.DOSING_FIELDS},
                "precautions": " ".join(review["notes"] + list(ck.ingredient(option["ingredient"])
                                                               .get("warnings") or [])[:1]),
                "source": f"{protocol['title']} — authorized by {auth['authorized_by']} "
                          f"({auth['registration']}), {auth['date']}",
            })
        if rows:
            result["prescription"] = rows
        else:
            blocked.append("None of the protocol's medicines is suitable for you without a clinician's review.")
    return result
