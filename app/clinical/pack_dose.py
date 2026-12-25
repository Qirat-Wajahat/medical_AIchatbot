"""The usual adult dose printed on the pack of a common non-prescription medicine.

It is the same text for every adult (data/clinical/pack_doses.json, from NHS pages and official labels), so it is not a
personal dose. It is left out whenever the patient's own facts could change it: a child, pregnancy, liver or kidney
disease, or a caution on the card. A personal dose still comes only from a clinician-approved protocol."""
import json
import os
import re
from functools import lru_cache

from app import ROOT_DIR

_FILE = os.path.join(ROOT_DIR, "data", "clinical", "pack_doses.json")
_CAN_SHOW = {"option", "everyday", "unverified"}
_NEEDS_ADVICE = re.compile(
    r"\b(?:liver|jigar|hepatitis|jaundice|cirrhosis|kidney\w*|gurd[ae]\w*|dialysis|alcohol\w*|pregnan\w*|hamla|breast ?feed\w*|"
    r"bab(?:y|ies)|infant|newborn|toddler|child(?:ren)?|bach\w+|kids?|(?:my|mera|meri|mere) (?:son|daughter|beta|beti))\b", re.IGNORECASE)
_DENIED = re.compile(r"\b(?:no|not|without|never|don'?t have)\b(?:(?!\b(?:but|only|just|and i|lekin|magar)\b)[^.,;!?])*",
                     re.IGNORECASE)


@lru_cache(maxsize=1)
def _doses() -> dict:
    with open(_FILE, encoding="utf-8") as handle:
        doses = json.load(handle)["doses"]
    return {name: entry for key, entry in doses.items() for name in (key, *entry["also"])}


def find(name: str) -> dict | None:
    """The entry for exactly one ingredient. "Paracetamol + caffeine" is another product, with another dose."""
    plain = re.sub(r"\([^)]*\)", " ", (name or "").lower())
    return _doses().get(" ".join(plain.split()))


def _other_product(entry: dict, product: str) -> bool:
    """Whether the pack in the photo is another form or strength than the one this dose is for."""
    product = (product or "").lower()
    if "tablet" in entry["for"] and re.search(r"syrup|suspension|drops|liquid|sachet|\bgel\b|cream|inject|infusion", product):
        return True
    ours, theirs = (re.search(r"(\d+(?:\.\d+)?) ?mg", text.lower()) for text in (entry["for"], product))
    return bool(ours and theirs and float(ours[1]) != float(theirs[1]))


def for_card(name: str, status: str, profile: dict, told: str = "", product: str = "") -> dict | None:
    """The pack dose to print on a medicine card, or None when somebody should advise instead. ``told``: the patient's
    own words. ``product``: the pack in the photo."""
    entry = find(name)
    if not entry or _other_product(entry, product) or status not in _CAN_SHOW or _NEEDS_ADVICE.search(_DENIED.sub(" ", told or "")):
        return None
    from app.clinical import everyday_care          # it imports this module
    known, age, _allergies = everyday_care._facts(told, profile)
    if known & {"pregnancy", "kidney disease"} or (age is not None and age < 18):
        return None
    if any(_NEEDS_ADVICE.search(str(item)) for item in (profile.get("conditions") or {}).get("items") or []):
        return None
    return entry
