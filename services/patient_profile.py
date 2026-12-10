"""Structured patient profile for one consultation.

The profile lives in the Flask session (plain JSON) and is updated from each
message. Unknown is never treated as "none": every list-type field carries a
status of ``unknown`` (not asked or not answered), ``none`` (the patient said
there are none), ``not_sure`` (the patient does not know) or ``reported``.

    profile = {
      "name": str | None, "name_declined": bool,
      "age": int | None, "age_text": str | None, "age_conflict": int | None,
      "sex": "female" | "male" | None,
      "pregnancy": "pregnant" | "breastfeeding" | "no" | "not_applicable" | None,
      "weight_kg": float | None,
      "conditions":        {"status", "items": [condition names]},
      "allergies":         {"status", "items": [allergy text]},
      "regular_medicines": {"status", "items": [{"name", "ingredients"}]},
      "illness_medicines": {"status", "items": [{"name", "ingredients", "when", "effect"}]},
    }
"""

from __future__ import annotations

import re

from services import clinical_knowledge

UNKNOWN, NONE, NOT_SURE, REPORTED = "unknown", "none", "not_sure", "reported"


def new_profile() -> dict:
    return {
        "name": None, "name_declined": False,
        "age": None, "age_text": None, "age_conflict": None,
        "sex": None, "pregnancy": None, "weight_kg": None,
        "conditions": {"status": UNKNOWN, "items": []},
        "allergies": {"status": UNKNOWN, "items": []},
        "regular_medicines": {"status": UNKNOWN, "items": []},
        "illness_medicines": {"status": UNKNOWN, "items": []},
    }


def ensure(value) -> dict:
    profile = new_profile()
    if isinstance(value, dict):
        for key in profile:
            if key in value:
                profile[key] = value[key]
    return profile


def is_minor(profile: dict) -> bool:
    return profile.get("age") is not None and profile["age"] < 18


# ---------------------------------------------------------------- vocabulary

_CONDITIONS = {
    "diabetes": r"diabet(?:es|ic)|sugar patient|blood sugar problem",
    "high blood pressure": r"high blood pressure|hypertension|high bp|bp patient|blood pressure patient",
    "asthma": r"asthma(?:tic)?",
    "heart disease": r"heart (?:disease|problem|condition|patient)|heart failure|angina",
    "kidney disease": r"kidney (?:disease|problem|failure|condition)|ckd",
    "liver disease": r"liver (?:disease|problem|condition)|hepatitis|cirrhosis",
    "stomach ulcer": r"(?:stomach |peptic |gastric )?ulcers?",
    "bleeding disorder": r"bleeding disorder|ha?emophilia",
    "epilepsy": r"epilep(?:sy|tic)|seizures?|fits",
    "thyroid disease": r"thyroid (?:problem|disease|condition)|hypothyroid(?:ism)?|hyperthyroid(?:ism)?",
}
_CONDITION_RE = {key: re.compile(rf"(?<![a-z])(?:{pattern})(?![a-z])") for key, pattern in _CONDITIONS.items()}
_FAMILY = re.compile(r"\b(?:my|his|her|our)\s+(?:mother|father|mom|dad|brother|sister|parents?|family|"
                     r"grand\w+|uncle|aunt|son|daughter|wife|husband)\b|\bfamily history\b")
_SELF_CONDITION_CUE = re.compile(
    r"\b(?:i have|i've got|i've had|i had|i am|i'm|history of|diagnosed with|suffer(?:ing)? from|"
    r"known case of|patient of|i also have)\b")

_NEG_ANSWER = re.compile(
    r"^(?:no|nope|nah|none|nothing|not really|no(?:ne)? at all|neither|nil|n/a|i don't|i do not|"
    r"i haven't|i have not|don't have any|no i don't)\b")
_YES_ANSWER = re.compile(r"^(?:yes|yeah|yep|yup|ya|i do|i have|sure)\b")
_NOT_SURE = re.compile(r"\b(?:not sure|don't know|dont know|do not know|no idea|can't remember|"
                       r"cannot remember|unsure|don't remember)\b")
_QUESTION = re.compile(r"\?\s*$|^(?:what|why|how|when|where|which|who|is|are|can|could|does|do|should|"
                       r"would|will|may|tell me|explain)\b")
_CORRECTION = re.compile(r"^(?:actually|sorry|i mean|correction|wait|no,? (?:i'm|i am))\b|\bi meant\b")

_AGE_SELF = re.compile(
    r"\b(?:i am|i'm|im|my age is|age is|aged|age:?)\s+(?:a\s+)?(?P<n>\d{1,3})\b(?!\s*(?:kg|kilo|lb|pound|%|"
    r"°|degree|percent|am\b|pm\b|times|hours?|minutes?|days?|weeks?|months? ago))"
    r"(?:\s*(?:years?|yrs?|y/?o)(?:\s*old)?)?\b"
    r"|\b(?P<n2>\d{1,3})\s*(?:years?|yrs?)\s*old\b|\b(?P<n3>\d{1,3})\s*(?:y/?o)\b"
    r"|\b(?P<m>\d{1,2})\s*months?\s*old\b")
_BARE_NUMBER = re.compile(r"^\s*(?:about\s+|around\s+)?(?P<n>\d{1,3})\s*(?:years?|yrs?)?(?:\s*old)?\s*[.!]?\s*$")

_SEX = re.compile(r"\b(?:i am|i'm)\s+(?:a\s+)?(?P<s>male|female|man|woman|boy|girl|lady|gentleman)\b"
                  r"|^(?P<s2>male|female|man|woman)\s*[.!]?$")
_PREGNANT = re.compile(r"\b(?:i am|i'm|i am currently|i'm currently)\s+(?:\d+\s+(?:weeks?|months?)\s+)?pregnant\b"
                       r"|^pregnant\b|\bexpecting a baby\b")
_NOT_PREGNANT = re.compile(r"\b(?:not pregnant|i'm not pregnant|i am not pregnant|no pregnancy)\b")
_BREASTFEEDING = re.compile(r"\b(?:breast ?feeding|nursing (?:my|a) baby|i'm nursing)\b")
_NOT_APPLICABLE = re.compile(r"\b(?:not applicable|n/?a|doesn't apply|does not apply|i'm (?:a )?(?:male|man)|"
                             r"i am (?:a )?(?:male|man))\b")

_WEIGHT = re.compile(r"\b(?P<v>\d{2,3}(?:\.\d)?)\s*(?P<u>kg|kgs|kilos?|kilograms?|lbs?|pounds?)\b")

_NO_ALLERGIES = re.compile(r"\b(?:no (?:known )?(?:drug |medicine |medication )?allerg(?:y|ies)|"
                           r"not allergic(?: to anything)?|don't have any allerg(?:y|ies)|"
                           r"do not have any allerg(?:y|ies)|nkda)\b")
_ALLERGIC_TO = re.compile(r"\ballergic to (?P<x>[^.;!?]+)|\ballergy to (?P<y>[^.;!?]+)"
                          r"|\b(?P<z>[a-z]+(?: [a-z]+)?) allergy\b")
_ALLERGY_STOP = re.compile(r"\b(?:but|since|which|that|when|so|because|and i|i also|also i|"
                           r"and my|it gives|it causes)\b")

_NO_MEDICINE = re.compile(r"\b(?:haven't|have not|didn't|did not|not)\s+(?:taken|take|tried|used)\s+"
                          r"(?:any(?:thing)?|any medicines?|any medication)|\bno medicines?\b|"
                          r"\bnot taking any(?:thing| medicines?)?\b|\bno medication\b")
_TOOK = re.compile(
    r"\b(?:i|i've|i have|i had|we)\s+(?:already\s+|just\s+|also\s+|only\s+)?"
    r"(?:took|taken|have taken|had taken|tried|used|had|gave myself|been taking|was taking)\s+(?P<rest>[^.!?;]+)"
    r"|\b(?:i am|i'm)\s+(?:already\s+|also\s+|currently\s+)?(?:taking|on|using)\s+(?P<rest2>[^.!?;]+)"
    r"|(?<!can )(?<!should )(?<!could )(?<!may )\bi\s+(?:take|use)\s+(?P<rest3>[^.!?;]+)")
_UNNAMED_MED = re.compile(r"\b(?:some|a|an|the)\s+(?:medicines?|medication|tablets?|pills?|syrups?|painkillers?|"
                          r"fever (?:medicine|tablet)s?)\b")
_WHEN = re.compile(r"\b(?:this morning|last night|yesterday(?: (?:morning|evening|night))?|today|this afternoon|"
                   r"this evening|an hour ago|\d+\s*(?:hours?|hrs?|minutes?|mins?)\s+ago|a few hours ago|"
                   r"at \d{1,2}(?::\d\d)?\s*(?:am|pm)?|twice|once|three times)\b")
_NO_EFFECT = re.compile(r"\b(?:still|didn't help|did not help|no relief|not working|didn't work|did not work|"
                        r"no effect|no difference|came back|returned|not helping|no improvement)\b")
_HELPED = re.compile(r"\b(?:helped|it worked|felt better|went down|relief)\b")
_REGULAR_CUE = re.compile(r"\b(?:daily|every day|regularly|for my|for (?:diabetes|bp|blood pressure|"
                          r"sugar|heart)|long[- ]term|every morning|every night)\b")
_SKIP = re.compile(r"^(?:skip|pass|prefer not(?: to say)?|i'd rather not|rather not|no thanks)\b")
_NAME_ANSWER = re.compile(r"^(?:my name is |it's |its |i am |i'm |this is |name is |call me )?"
                          r"(?P<n>[a-z][a-z'\-]+(?: [a-z][a-z'\-]+){0,3})\s*[.!]?$")
_NOT_NAME_WORDS = {
    "yes", "no", "ok", "okay", "sure", "fine", "nothing", "none", "nope", "skip", "thanks", "thank",
    "hello", "hi", "hey", "the", "a", "not", "dont", "don't", "i", "fever", "pain", "same", "better",
    "worse", "maybe", "idk", "unknown",
}


# ---------------------------------------------------------------- parsing helpers

def _items(profile: dict, field: str) -> dict:
    value = profile.get(field)
    if not isinstance(value, dict):
        value = {"status": UNKNOWN, "items": []}
        profile[field] = value
    value.setdefault("items", [])
    value.setdefault("status", UNKNOWN)
    return value


def _clean_allergen(text: str) -> list[str]:
    text = _ALLERGY_STOP.split(text)[0]
    parts = re.split(r",|\band\b|\bor\b|/", text)
    cleaned = []
    for part in parts:
        part = re.sub(r"^(?:some|the|a|an|to|medicines? like|drugs? like)\s+", "", part.strip())
        part = re.sub(r"\s+(?:medicines?|drugs?|tablets?)$", "", part).strip(" '\"")
        if part and len(part) <= 40 and part not in {"it", "them", "anything", "something", "medicine"}:
            cleaned.append(part)
    return cleaned


def _medicine_items(rest: str) -> list[dict]:
    found = clinical_knowledge.find_medicines(rest)
    return [{"name": med["name"], "ingredients": med["ingredients"]} for med in found]


def is_question(text: str) -> bool:
    return bool(_QUESTION.search((text or "").strip().lower()))


def age_mentioned(text: str) -> bool:
    return bool(_AGE_SELF.search((text or "").lower()))


# ---------------------------------------------------------------- main parser

def parse(text: str, profile: dict, pending: dict | None = None, *, raw: str | None = None) -> list[dict]:
    """Update ``profile`` from one message and return the list of changes.

    ``pending`` is the question asked last turn, so short answers ("25", "no",
    "penicillin", "Panadol") are read in context. Questions are never treated as
    answers.
    """
    text = re.sub(r"\s+", " ", (text or "").lower().replace("’", "'")).strip()
    raw_lower = re.sub(r"\s+", " ", (raw or text).lower().replace("’", "'")).strip()
    pending = pending or {}
    field = pending.get("field") if pending.get("kind") == "profile" else None
    changes: list[dict] = []
    if not text:
        return changes
    question = is_question(text)
    correction = bool(_CORRECTION.search(text))

    # --- age
    age = None
    age_match = _AGE_SELF.search(text)
    if age_match:
        if age_match.group("m"):
            age = 0
        else:
            age = int(age_match.group("n") or age_match.group("n2") or age_match.group("n3"))
    elif field in ("age", "confirm_age") and not question:
        bare = _BARE_NUMBER.match(text)
        if bare:
            age = int(bare.group("n"))
    if age is not None and 0 <= age <= 120:
        current = profile.get("age")
        if current is None or field == "confirm_age" or correction or current == age:
            if current != age:
                changes.append({"type": "age", "value": age, "previous": current})
            profile["age"] = age
            profile["age_text"] = "under 1 year" if age == 0 else f"{age} years"
            profile["age_conflict"] = None
        else:
            profile["age_conflict"] = age
            changes.append({"type": "age_conflict", "value": age, "previous": current})
    elif field == "age" and not question and _SKIP.search(text):
        changes.append({"type": "declined", "field": "age"})

    # --- sex / pregnancy / breastfeeding
    sex = _SEX.search(text)
    if sex:
        word = sex.group("s") or sex.group("s2")
        value = "female" if word in ("female", "woman", "girl", "lady") else "male"
        if profile.get("sex") != value:
            profile["sex"] = value
            changes.append({"type": "sex", "value": value})
        if value == "male" and profile.get("pregnancy") is None:
            profile["pregnancy"] = "not_applicable"
    if _NOT_PREGNANT.search(text):
        profile["pregnancy"] = "no"
        changes.append({"type": "pregnancy", "value": "no"})
    elif _PREGNANT.search(text) and not question:
        profile["pregnancy"] = "pregnant"
        profile["sex"] = "female"
        changes.append({"type": "pregnancy", "value": "pregnant"})
    elif _BREASTFEEDING.search(text) and not question and not re.search(r"\bnot\b", text):
        profile["pregnancy"] = "breastfeeding"
        profile["sex"] = "female"
        changes.append({"type": "pregnancy", "value": "breastfeeding"})
    elif field == "pregnancy" and not question:
        if _NOT_APPLICABLE.search(text):
            profile["pregnancy"] = "not_applicable"
            changes.append({"type": "pregnancy", "value": "not_applicable"})
        elif _NEG_ANSWER.search(text):
            profile["pregnancy"] = "no"
            changes.append({"type": "pregnancy", "value": "no"})
        elif _NOT_SURE.search(text):
            changes.append({"type": "pregnancy", "value": "not_sure"})

    # --- weight
    weight = _WEIGHT.search(text)
    if weight:
        value = float(weight.group("v"))
        if weight.group("u").startswith(("lb", "pound")):
            value = round(value * 0.4536, 1)
        if 2 <= value <= 300:
            profile["weight_kg"] = value
            changes.append({"type": "weight", "value": value})

    # --- conditions
    conditions = _items(profile, "conditions")
    if not question and not _FAMILY.search(text):
        found = []
        for key, pattern in _CONDITION_RE.items():
            match = pattern.search(text)
            if not match:
                continue
            prefix = text[max(0, match.start() - 40):match.start()]
            if re.search(r"\b(?:no|not|don't|do not|never|without)\b[^,.]*$", prefix):
                continue
            if field == "conditions" or _SELF_CONDITION_CUE.search(prefix) or re.search(
                    rf"\b(?:i'm|i am) (?:a )?{key.split()[0]}", text):
                found.append(key)
        for key in found:
            if key not in conditions["items"]:
                conditions["items"].append(key)
                changes.append({"type": "condition", "value": key,
                                "previous_status": conditions["status"]})
        if found:
            conditions["status"] = REPORTED
    if field == "conditions" and not question and not conditions["items"]:
        if re.search(r"\b(?:no (?:medical |chronic |long[- ]term )?(?:conditions?|problems?|illness|"
                     r"diseases?)|healthy|nothing like that)\b", text) or _NEG_ANSWER.search(text):
            conditions["status"] = NONE
            changes.append({"type": "conditions_none"})
        elif _NOT_SURE.search(text):
            conditions["status"] = NOT_SURE
            changes.append({"type": "conditions_not_sure"})
    elif re.search(r"\bno (?:medical|chronic|long[- ]term) (?:conditions?|problems?|illness)\b", text) \
            and not conditions["items"]:
        conditions["status"] = NONE
        changes.append({"type": "conditions_none"})

    # --- allergies
    allergies = _items(profile, "allergies")
    if not question:
        if _FAMILY.search(text) and not re.search(r"\b(?:i'm|i am|i have)\b", text):
            pass        # "my mother is allergic to penicillin" is not the patient's allergy
        elif _NO_ALLERGIES.search(text) or (field == "allergies" and (
                _NEG_ANSWER.search(text) or _NOT_APPLICABLE.search(text)) and not _ALLERGIC_TO.search(text)):
            if allergies["items"]:
                changes.append({"type": "allergy_contradiction", "items": list(allergies["items"])})
            else:
                allergies["status"] = NONE
                changes.append({"type": "allergies_none"})
        else:
            new_items = []
            source = raw_lower if _ALLERGIC_TO.search(raw_lower) else text
            for match in _ALLERGIC_TO.finditer(source):
                chunk = match.group("x") or match.group("y")
                if chunk:
                    new_items += _clean_allergen(chunk)
                elif match.group("z") and field == "allergies":
                    new_items += _clean_allergen(match.group("z"))
                elif match.group("z") and clinical_knowledge.find_medicines(match.group("z"), fuzzy=False):
                    new_items += _clean_allergen(match.group("z"))
            if not new_items and field == "allergies":
                if _NOT_SURE.search(text):
                    allergies["status"] = NOT_SURE
                    changes.append({"type": "allergies_not_sure"})
                elif _YES_ANSWER.search(text) and len(text.split()) <= 3:
                    changes.append({"type": "allergy_unspecified"})
                elif not _YES_ANSWER.search(text):
                    meds = clinical_knowledge.find_medicines(text)
                    if meds:
                        new_items = [med["name"] for med in meds]
                    elif len(text.split()) <= 4 and re.fullmatch(r"[a-z ,\-]+", text):
                        new_items = _clean_allergen(text)
            for item in new_items:
                if item not in allergies["items"]:
                    previous = allergies["status"]
                    allergies["items"].append(item)
                    allergies["status"] = REPORTED
                    changes.append({"type": "allergy", "value": item, "previous_status": previous})

    # --- medicines (taken for this illness, or regular)
    illness = _items(profile, "illness_medicines")
    regular = _items(profile, "regular_medicines")
    if not question:
        took = _TOOK.search(raw_lower) or _TOOK.search(text)
        meds: list[dict] = []
        rest = ""
        if took:
            rest = took.group("rest") or took.group("rest2") or took.group("rest3") or ""
            meds = _medicine_items(rest)
            if not meds and _UNNAMED_MED.search(rest) and not re.search(r"\ballergic\b", text):
                meds = [{"name": "an unnamed medicine", "ingredients": []}]
        elif field in ("illness_medicines", "regular_medicines", "medicine_name") and not _NEG_ANSWER.search(text):
            meds = _medicine_items(text)
            rest = text
        target_field = field if field in ("illness_medicines", "regular_medicines") else None
        if meds and not re.search(r"\ballergic\b", rest):
            for med in meds:
                is_regular = (target_field == "regular_medicines"
                              or (target_field is None and (bool(_REGULAR_CUE.search(text)) or any(
                                  clinical_knowledge.ingredient(i).get("prescription_only")
                                  and i not in ("amoxicillin", "clavulanic acid", "azithromycin")
                                  for i in med["ingredients"]))))
                bucket = regular if is_regular else illness
                if field == "medicine_name":
                    bucket = illness
                    illness["items"] = [item for item in illness["items"]
                                        if item["name"] != "an unnamed medicine"]
                existing = next((item for item in bucket["items"] if item["name"] == med["name"]), None)
                when = _WHEN.search(rest)
                effect = ("no improvement" if _NO_EFFECT.search(text)
                          else "helped" if _HELPED.search(text) else None)
                if existing:
                    if when:
                        existing["when"] = when.group(0)
                    if effect:
                        existing["effect"] = effect
                    changes.append({"type": "medicine_repeat", "value": med["name"]})
                    continue
                item = {"name": med["name"], "ingredients": med["ingredients"],
                        "when": when.group(0) if when else None, "effect": None if is_regular else effect}
                bucket["items"].append(item)
                bucket["status"] = REPORTED
                changes.append({"type": "regular_medicine" if is_regular else "illness_medicine",
                                "value": med["name"], "ingredients": med["ingredients"]})
        elif _NO_MEDICINE.search(text) or (target_field and _NEG_ANSWER.search(text)):
            bucket = regular if (target_field == "regular_medicines" or _REGULAR_CUE.search(text)) else illness
            if not bucket["items"]:
                bucket["status"] = NONE
                changes.append({"type": "regular_none" if bucket is regular else "illness_none"})
        elif target_field and _NOT_SURE.search(text):
            changes.append({"type": "medicine_not_sure"})

    # --- name, only when we asked for it
    if field == "name" and not question:
        if _SKIP.search(text):
            profile["name_declined"] = True
            changes.append({"type": "declined", "field": "name"})
        else:
            match = _NAME_ANSWER.match(text)
            words = match.group("n").split() if match else []
            if words and not (set(words) & _NOT_NAME_WORDS) and not clinical_knowledge.find_medicines(
                    text, fuzzy=False) and not age_match:
                original = re.search(re.escape(match.group("n")), raw or text, re.IGNORECASE)
                display = original.group(0) if original else match.group("n")
                profile["name"] = " ".join(w[:1].upper() + w[1:] for w in display.split())
                changes.append({"type": "name", "value": profile["name"]})
    return changes


def strip_profile_clauses(text: str, mentions_symptom) -> str:
    """Remove clauses that only carry profile facts, so "I've had diabetes for
    5 years" never sets the onset of a symptom. ``mentions_symptom(clause)``
    decides whether a clause also reports a symptom (those are kept)."""
    pieces = re.split(r"([.!?;,]|\bbut\b)", text or "")
    kept = []
    for piece in pieces:
        lowered = piece.lower()
        profile_like = (
            any(p.search(lowered) for p in _CONDITION_RE.values())
            or _ALLERGIC_TO.search(lowered) or _NO_ALLERGIES.search(lowered)
            or _AGE_SELF.search(lowered) or _WEIGHT.search(lowered)
            or (_TOOK.search(lowered) and clinical_knowledge.find_medicines(lowered))
        )
        if profile_like and not mentions_symptom(piece):
            continue
        kept.append(piece)
    return "".join(kept)


def describe_list(profile: dict, field: str, empty_text: str = "none reported") -> str:
    value = _items(profile, field)
    if value["status"] == UNKNOWN and not value["items"]:
        return "not yet known"
    if value["status"] == NOT_SURE and not value["items"]:
        return "not sure"
    if not value["items"]:
        return empty_text
    rendered = []
    for item in value["items"]:
        if isinstance(item, dict):
            text = item["name"]
            ings = [clinical_knowledge.short_name(i).lower() for i in item.get("ingredients", [])]
            if ings and item["name"].lower() not in ings:
                text += f" ({', '.join(ings)})"
            if item.get("when"):
                text += f", {item['when']}"
            if item.get("effect") == "no improvement":
                text += ", symptoms continued"
            elif item.get("effect") == "helped":
                text += ", helped"
            rendered.append(text)
        else:
            rendered.append(str(item))
    return "; ".join(rendered)
