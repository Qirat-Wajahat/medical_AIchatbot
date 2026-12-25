"""Minor complaints that are answered straight away, without a safety question.

"I feel weak these days" or "my lips are dry" gets a low-risk supplement or remedy at once (see
data/clinical/everyday_care.json). Who should ask a pharmacist first is written on the product instead of being
asked. The normal consultation keeps the message when it names anything more: another symptom, a danger sign, a
baby or somebody else, or a named medicine."""
import json
import os
import re
from functools import lru_cache

from app import ROOT_DIR
from app.clinical import pack_dose, product_examples, warning_signs
from app.conversation import symptom_tracker

_FILE = os.path.join(ROOT_DIR, "data", "clinical", "everyday_care.json")

# Anything here means the complaint is more than a minor one.
_MORE_THAN_MINOR = re.compile(
    r"\b(?:sudden\w*|severe\w*|extreme\w*|unbearable|worst|blood\w*|bleed\w*|vomit\w*|faint\w*|collaps\w*|unconscious|"
    r"chest|breath\w*|seizure|fits?|confus\w*|slur\w*|paraly\w*|numb\w*|weight loss|los(?:t|ing) weight|"
    r"fever|bukhar|infect\w*|swell\w*|swollen|pus|overdose|suicid\w*|depress\w*|cancer|chemo\w*|"
    r"bab(?:y|ies)|infant|newborn|toddler|child(?:ren)?|\d+ ?(?:-| )?months? old|pain\w*|hurts?|dard)\b", re.IGNORECASE)
# "no pain", "without fever or swelling": what the patient does not have must not count as something they have.
_DENIED = re.compile(r"\b(?:no|not|without|never|don'?t have|nahi)\b[^.,;!?]*", re.IGNORECASE)
_LONG = re.compile(r"\b(?:months?|years?|mahin\w*|saal\w*|(?:[3-9]|\d\d|three|four|five|six|several|many|few) weeks?|"
                   r"long time)\b", re.IGNORECASE)
_SPECIFICS = {
    "pregnancy": r"pregnan\w*|breast ?feed\w*|hamla",
    "kidney disease": r"kidney\w*|dialysis|gurd[ae]\w*",
    "heart disease": r"heart (?:disease|failure|patient|problem|condition)",
    "high blood pressure": r"high (?:blood pressure|bp)|hypertension|bp patient|(?:blood pressure|bp) (?:medicines?|tablets?|pills?)",
    "diabetes": r"diabet\w*|sugar patient",
    "asthma": r"asthma\w*",
}
_AGE = re.compile(r"\b(?:i(?:'m| am)|my age is|age:?) (\d{1,2})\b(?! ?(?:kg|kilos?|days?|weeks?|months?))", re.IGNORECASE)


@lru_cache(maxsize=1)
def _data() -> dict:
    with open(_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def conditions() -> list[dict]:
    return _data()["conditions"]


@lru_cache(maxsize=1)
def _compiled() -> tuple:
    return tuple((entry, [re.compile(p, re.IGNORECASE) for p in entry["match"]],
                  [re.compile(p, re.IGNORECASE) for p in entry["unless"]]) for entry in conditions())


def find(text: str) -> list[dict]:
    """The minor complaints in ``text`` (two at most), or nothing when it also describes something more."""
    text = re.sub(r"\s+", " ", (text or "").replace("\u2019", "'")).strip()
    reported = _DENIED.sub(" ", text)
    found = [(entry, unless) for entry, match, unless in _compiled() if any(p.search(text) for p in match)]
    if len(found) > 1:                       # "vitamins for weakness" is about the weakness
        found = [(e, u) for e, u in found if e["id"] != "supplements"]
    if not found or len(found) > 2 or _MORE_THAN_MINOR.search(reported):
        return []
    if any(p.search(reported) for _entry, unless in found for p in unless):
        return []
    if any(sign["status"] != "absent" for sign in warning_signs.detect(text).values()):
        return []
    allowed = {symptom for entry, _unless in found for symptom in entry["symptoms"]}
    others = {m.key for m in symptom_tracker.find_mentions(text.lower()) if m.status in ("present", "possible")} - allowed
    return [] if others else [entry for entry, _unless in found]


def lasts_long(text: str) -> bool:
    return bool(_LONG.search(text or ""))


def _facts(text: str, profile: dict) -> tuple[set, int | None, list]:
    """What the patient already told us: conditions, age and allergies."""
    reported = _DENIED.sub(" ", text or "")
    known = {name for name, pattern in _SPECIFICS.items() if re.search(rf"\b(?:{pattern})\b", reported, re.IGNORECASE)}
    known |= {str(item).lower() for item in (profile.get("conditions") or {}).get("items") or []}
    if profile.get("pregnancy") in ("pregnant", "not_sure") or profile.get("breastfeeding") == "yes":
        known.add("pregnancy")
    age = _AGE.search(text or "")
    allergies = [str(a).lower() for a in (profile.get("allergies") or {}).get("items") or []]
    allergies += [m[1].lower() for m in re.finditer(r"\ballerg\w+ to ([a-z]{4,})", reported, re.IGNORECASE)]
    return known, int(age[1]) if age else profile.get("age"), allergies


def products_for(names, text: str, profile: dict) -> tuple[list[dict], list[str]]:
    """(cards, why others were left out), from what the patient already told us: a product they are allergic to, too
    young for, or that does not suit their condition is not shown."""
    known, age, allergies = _facts(text, profile)
    cards, left_out = [], []
    for name in dict.fromkeys(names):
        spec = _data()["products"][name]
        described = f"{name} {spec['name']}".lower()
        reason = next((why for fact, why in spec["not_for"].items() if fact in known), None)
        if any(len(a) > 3 and a in described for a in allergies):
            reason = "you told me you are allergic to it"
        elif age is not None and age < spec["min_age"]:
            reason = "a pharmacist or doctor should choose it at your age"
        if reason:
            left_out.append(f"{spec['name']}: {reason}.")
            continue
        notes = [caution for fact, caution in spec["cautions"].items() if fact in known]
        if age is not None and age < 18:
            notes.append("You are under 18, so check with a parent and a pharmacist first.")
        example = product_examples.listed_product(*spec["photo"])
        cards.append({"name": spec["name"], "pack_dose": pack_dose.for_card(
                          name, "caution" if notes else "everyday", profile, text, (example or {}).get("product_name") or ""), "use": spec["use"], "status": "caution" if notes else "everyday",
                      "notes": notes, "ask_first": spec["ask_first"] if not notes else None,
                      "pregnancy": "pregnancy" in {**spec["cautions"], **spec["not_for"]} and "pregnancy" not in known,
                      "example": example})
    return cards, left_out


def start_now(present) -> dict | None:
    """Something harmless to start at once while the consultation still asks its question (ORS for diarrhoea)."""
    return next((advice for symptom, advice in _data()["start_now"].items() if symptom in present), None)
