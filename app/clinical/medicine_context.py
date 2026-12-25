import re


AGE_QUESTION = (
    "Before I can help you understand the dosage information, could you tell me "
    "the patient's age? Is this medicine for you or someone else?"
)

_AGE_PATTERN = re.compile(
    r"(?P<value>\d{1,3})\s*(?P<unit>months?|mos?|years?|yrs?|yo|y/o)"
    r"(?:\s+old)?\b|"
    r"(?P<hyphen_value>\d{1,3})\s*-\s*(?P<hyphen_unit>month|year)\s*-\s*old\b",
    re.IGNORECASE,
)
_SELF_RECIPIENT = re.compile(
    r"\b(?:for me|for myself|for my own use|the medicine is for me|"
    r"i am the patient)\b",
    re.IGNORECASE,
)
_OTHER_RECIPIENT = re.compile(
    r"\b(?:for\s+(?:my|the)\s+)?(?P<relation>"
    r"baby|infant|child|son|daughter|mother|mom|father|dad|wife|husband|"
    r"partner|sister|brother|parent)\b"
    r"|\b(?:someone else|another person|not for me)\b",
    re.IGNORECASE,
)
_PATIENT_RECIPIENT = re.compile(r"\b(?:the\s+)?patient\b", re.IGNORECASE)
_DOSAGE_INTENT = re.compile(
    r"\b(?:how much(?:\s+quantity)?\b.*?\b(?:take|give|use)|"
    r"how much should|how much of|how many (?:tablets?|capsules?|"
    r"drops?|ml|milliliters?)|dosage|dose|how often|how frequently|"
    r"recommended dosage|recommended dose|amount of (?:this|the) medicine|"
    r"(?:recorded\s+)?usage(?:\s+instructions?)?|"
    r"how should i use|how do i use)\b",
    re.IGNORECASE,
)
_SUITABILITY_INTENT = re.compile(
    r"\b(?:can i give|can i take|suitable for my age|safe for (?:my age|a child)|"
    r"give this medicine to my child|is this suitable|is this safe for|"
    r"is this okay for|is this ok for)\b",
    re.IGNORECASE,
)
_SIDE_EFFECT_INTENT = re.compile(
    r"\b(?:side effects?|adverse effects?|what reactions|interact(?:ions?)?|"
    r"does .{1,50}\b(?:cause|make me)|will .{1,50}\bmake me)\b",
    re.IGNORECASE,
)
_INDICATION_INTENT = re.compile(
    r"\b(?:what (?:is|are) (?:this|that|it|the medicine|this medicine) for|"
    r"what does (?:this|that|it|the medicine) do|what is .+? (?:used )?for)\b",
    re.IGNORECASE,
)
_RECOMMENDATION_INTENT = re.compile(
    r"\b(?:(?:what|which)\s+(?:medicines?|medications?|drugs?)\s+"
    r"(?:(?:should|can|could|do)\s+)?(?:i|we)\s+(?:take|use|try)|"
    r"(?:what|which)\s+(?:medicine|medication)\s+"
    r"(?:(?:would|might|could)\s+(?:help|work)|"
    r"(?:is|are)\s+(?:relevant|appropriate|suitable)\b)|"
    r"recommend (?:a|an) medicine|what medicine do you recommend|"
    r"what should i take for)\b",
    re.IGNORECASE,
)
_OVERDOSE_SIGNAL = re.compile(
    r"\b(?:overdose|took too much|taken too much|more than (?:the )?directed|"
    r"too many (?:tablets?|capsules?|pills?)|accidentally took extra|"
    r"(?:accidentally\s+)?(?:took|taken|gave|given)\s+(?:(?:an?)\s+)?(?:\d+\s+)?"
    r"(?:extra(?:\s+(?:doses?|tablets?|capsules?|pills?|ml))?|"
    r"additional|more than prescribed)|extra dose|double dose|"
    r"wrong dose|exceeded the dose)\b",
    re.IGNORECASE,
)
# "I took 40 tablets", "he swallowed the whole bottle", "10 goliyan kha li": a count no leaflet allows at once.
_PILLS = r"(?:tablets?|capsules?|pills?|tabs?|softgels?|goliy?an?|goliya)"
_MANY = r"(?:[6-9]|[1-9]\d+|six|seven|eight|nine|ten|dozen|fifteen|twenty|thirty|forty|fifty|(?:a )?handful(?: of)?)"
_LARGE_AMOUNT = re.compile(
    rf"\b(?:took|taken|swallowed|ate|eaten|had)\b[^.!?]{{0,25}}?\b{_MANY}\s+(?:\w+\s+){{0,2}}?{_PILLS}\b|"
    r"\b(?:took|taken|swallowed|ate|eaten|drank|drunk)\b[^.!?]{0,15}?\b(?:whole|entire|full|all the)\s+(?:\w+\s+){0,2}?"
    r"(?:strip|bottle|pack|packet|box|tablets|pills|capsules)\b|"
    rf"\b{_MANY}\s+(?:\w+\s+){{0,2}}?{_PILLS}\s+(?:kha|khaa|le)\s*(?:li|liya|lee|gaya|gayi)\w*\b", re.IGNORECASE)
_OVER_TIME = re.compile(r"\b(?:days?|weeks?|months?|years?|daily|course|din|haft\w+|mahin\w+)\b", re.IGNORECASE)
_NEGATED_OVERDOSE = re.compile(
    r"\b(?:not|never|no)\b(?:\W+\w+){0,4}\W*$",
    re.IGNORECASE,
)

DETAIL_QUESTIONS = {
    "weight": "What is the patient's current weight, including the unit?",
    "allergies": "Does the patient have any known medicine allergies?",
    "current_medicines": "What medicines or supplements is the patient currently taking?",
    "medical_conditions": "Does the patient have any relevant medical conditions?",
    "pregnancy_or_breastfeeding": "Is pregnancy or breastfeeding relevant for the patient?",
    "previous_doses": "What dose was already taken, and when?",
}


def classify_medicine_intent(message: str) -> str | None:
    text = (message or "").strip()
    if _DOSAGE_INTENT.search(text):
        return "dosage"
    if _SUITABILITY_INTENT.search(text):
        return "suitability"
    if _SIDE_EFFECT_INTENT.search(text):
        return "side_effects"
    if _INDICATION_INTENT.search(text):
        return "indication"
    if _RECOMMENDATION_INTENT.search(text):
        return "recommendation"
    return None


def is_possible_overdose(message: str) -> bool:
    text = message or ""
    large = [] if _OVER_TIME.search(text) else _LARGE_AMOUNT.finditer(text)
    for match in (*_OVERDOSE_SIGNAL.finditer(text), *large):
        prefix = text[max(0, match.start() - 45):match.start()]
        if not _NEGATED_OVERDOSE.search(prefix):
            return True
    return False


def new_patient_context() -> dict:
    return {
        "patient_age_months": None,
        "patient_age_display": None,
        "user_age_months": None,
        "user_age_display": None,
        "reported_age_months": None,
        "intended_for": None,
        "age_conflict": False,
        "weight": None,
        "allergies": None,
        "current_medicines": None,
        "medical_conditions": None,
        "pregnancy_or_breastfeeding": None,
        "previous_doses": None,
    }


def _age_mentions(text: str) -> list[dict]:
    found = []
    for match in _AGE_PATTERN.finditer(text or ""):
        value_text = match.group("value") or match.group("hyphen_value")
        unit = (match.group("unit") or match.group("hyphen_unit") or "").lower()
        value = int(value_text)
        if unit.startswith("month") or unit == "mos":
            months = value
            display = f"{value} {'month' if value == 1 else 'months'}"
        else:
            months = value * 12
            display = f"{value} {'year' if value == 1 else 'years'}"
        if months > 120 * 12:
            months = None

        prefix = re.split(r"[.!?;,]", (text or "")[:match.start()].lower())[-1]
        if re.search(r"\b(?:i am|i'm|my age is)(?:\s+\w+){0,3}\s*$", prefix):
            kind = "self"
        elif re.search(r"\b(?:the\s+)?patient(?:'s)?(?:\s+\w+){0,3}\s*$", prefix):
            kind = "patient"
        elif re.search(
            r"\b(?:my|the)\s+(?:baby|infant|child|son|daughter|mother|mom|"
            r"father|dad|wife|husband|partner|sister|brother|parent)"
            r"(?:\s+\w+){0,3}\s*$",
            prefix,
        ):
            kind = "other"
        else:
            kind = None
        found.append({"age_months": months, "display": display, "kind": kind})
    return found


def _recipient(text: str) -> str | None:
    other = _OTHER_RECIPIENT.search(text or "")
    if other:
        return f"other:{(other.group('relation') or 'other').lower()}"
    if _SELF_RECIPIENT.search(text or ""):
        return "self"
    if _PATIENT_RECIPIENT.search(text or ""):
        return "patient"
    return None


def update_patient_context(message: str, current_context=None, awaiting_age=False) -> dict:
    context = new_patient_context()
    if isinstance(current_context, dict):
        context.update(current_context)

    text = (message or "").strip()
    ages = _age_mentions(text)
    recipient = _recipient(text)
    if recipient and recipient != context.get("intended_for"):
        context["patient_age_months"] = None
        context["patient_age_display"] = None
        context["reported_age_months"] = None
        context["age_conflict"] = False
        context["intended_for"] = recipient
        if recipient == "self" and context.get("user_age_months") is not None:
            context["patient_age_months"] = context["user_age_months"]
            context["patient_age_display"] = context.get("user_age_display")

    if ages:
        self_ages = [age for age in ages if age["kind"] == "self"]
        patient_ages = [age for age in ages if age["kind"] == "patient"]
        other_ages = [age for age in ages if age["kind"] == "other"]
        if len(self_ages) == 1 and self_ages[0]["age_months"] is not None:
            context["user_age_months"] = self_ages[0]["age_months"]
            context["user_age_display"] = self_ages[0]["display"]

        if recipient == "self":
            eligible = self_ages or (ages if len(ages) == 1 else [])
        elif recipient and recipient.startswith("other:"):
            eligible = other_ages or [
                age for age in ages
                if age["kind"] != "self" and age["age_months"] is not None
            ]
        elif recipient == "patient":
            eligible = patient_ages or (ages if len(ages) == 1 else [])
        elif context.get("intended_for") == "self":
            eligible = self_ages or (ages if len(ages) == 1 else [])
        elif context.get("intended_for") and awaiting_age:
            eligible = [age for age in ages if age["kind"] != "self"]
        elif awaiting_age and len(ages) == 1:
            eligible = ages
        else:
            eligible = []

        if len(eligible) == 1 and eligible[0]["age_months"] is not None:
            age = eligible[0]
            if (
                age["kind"] == "self"
                and recipient != "self"
                and context.get("intended_for") != "self"
            ):
                context["user_age_months"] = age["age_months"]
                context["user_age_display"] = age["display"]
                context["reported_age_months"] = age["age_months"]
            elif recipient or context.get("intended_for"):
                context["patient_age_months"] = age["age_months"]
                context["patient_age_display"] = age["display"]
                context["reported_age_months"] = None
                context["age_conflict"] = False
            elif awaiting_age:
                context["reported_age_months"] = age["age_months"]
                context["reported_age_display"] = age["display"]
                context["age_conflict"] = False
        elif len(ages) > 1 and not eligible:
            context["patient_age_months"] = None
            context["patient_age_display"] = None
            context["age_conflict"] = True
    elif awaiting_age and re.fullmatch(r"\s*\d{1,3}\s*", text):
        context["age_conflict"] = True

    if re.search(r"\b(?:no known allergies|no allergies|not allergic to anything)\b", text, re.I):
        context["allergies"] = []
    else:
        allergy = re.search(r"\ballergic to\s+([^,.;!?]+)", text, re.I)
        if allergy:
            context["allergies"] = [allergy.group(1).strip()]

    if re.search(r"\b(?:no other medicines|not taking any medicines|take no medicines)\b", text, re.I):
        context["current_medicines"] = []
    else:
        medication = re.search(
            r"\b(?:currently taking|also taking|i take|taking)\s+([^,.;!?]+)",
            text,
            re.I,
        )
        if medication:
            context["current_medicines"] = [medication.group(1).strip()]

    if re.search(
        r"\b(?:no relevant medical conditions|no medical conditions|no chronic conditions|"
        r"no relevant medical history)\b",
        text,
        re.I,
    ):
        context["medical_conditions"] = []
    else:
        conditions = (
            "diabetes", "asthma", "kidney disease", "liver disease", "heart disease",
            "high blood pressure", "hypertension", "stomach ulcer", "bleeding disorder",
            "epilepsy", "seizures",
        )
        reported = [
            condition for condition in conditions
            if re.search(
                rf"\b(?:have|diagnosed with|history of)\s+(?:\w+\s+)?{re.escape(condition)}\b",
                text,
                re.I,
            )
        ]
        if reported:
            context["medical_conditions"] = reported

    if re.search(r"\b(?:no doses taken|haven't taken any doses|have not taken any doses)\b", text, re.I):
        context["previous_doses"] = []
    elif re.search(r"\b(?:already took|last dose|dose was|i took|we gave)\b", text, re.I):
        context["previous_doses"] = [text]

    weight = re.search(r"\b(\d+(?:\.\d+)?)\s*(kg|kilograms?|lb|lbs|pounds?)\b", text, re.I)
    if weight:
        context["weight"] = {"value": float(weight.group(1)), "unit": weight.group(2).lower()}

    if re.search(r"\b(?:not pregnant|not breastfeeding|neither pregnant nor breastfeeding)\b", text, re.I):
        context["pregnancy_or_breastfeeding"] = False
    elif re.search(r"\b(?:pregnant|breastfeeding|nursing)\b", text, re.I):
        context["pregnancy_or_breastfeeding"] = True
    return context


def age_question_for(context: dict) -> str:
    if context.get("age_conflict"):
        return "I noticed unclear or conflicting ages. What is the patient's age in years or months?"
    if context.get("patient_age_months") is not None:
        if not context.get("intended_for"):
            return "Is the medicine for you or someone else? I want to make sure I use the right patient's age."
        return ""
    intended_for = context.get("intended_for")
    if intended_for and intended_for.startswith("other:"):
        relation = intended_for.split(":", 1)[1]
        if relation in {"baby", "infant", "child", "son", "daughter"}:
            return f"What is the {relation}'s age in years or months? I need that before checking dosage information."
        return "What is the patient's age in years or months? I need that before checking dosage information."
    if context.get("reported_age_months") is not None:
        return (
            "Is the medicine for you or someone else? I don't want to assume that "
            "the age you gave is the patient's age."
        )
    if context.get("user_age_months") is not None:
        return (
            "Is the medicine for you or someone else? If it is for you, I can use "
            "your age; otherwise, I need the patient's age."
        )
    return AGE_QUESTION


def is_age_known_in_context(context: dict) -> bool:
    return (
        context.get("patient_age_months") is not None
        and bool(context.get("intended_for"))
        and not context.get("age_conflict")
    )


def question_for_missing_information(field: str) -> str:
    return DETAIL_QUESTIONS.get(field, "What additional information does the product information require?")
