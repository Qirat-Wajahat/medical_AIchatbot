"""The medicines usually considered for an everyday illness (data/clinical/condition_medicines.json, from the NHS pages).

The care protocols list little more than paracetamol and ibuprofen, so those two used to appear for almost everything.
This guide puts the medicine for the illness itself first and works without the AI model. It only chooses what fits the
problem: consultation.add_ai_medicines still checks every medicine against the patient's answers."""
import json
import logging
import os
import re
from functools import lru_cache

from app import ROOT_DIR
from app.clinical import clinical_knowledge as ck, medicine_fit

logger = logging.getLogger(__name__)
_PATH = os.path.join(ROOT_DIR, "data", "clinical", "condition_medicines.json")
MAX_SPECIFIC = 3
_PAINKILLERS = {"paracetamol", "ibuprofen"}
_NSAIDS = {"ibuprofen", "diclofenac"}
_FEVER = re.compile(r"\bfever|bukh[ao]+r|dengue|\bflu\b", re.IGNORECASE)
_NOT_FEVER = re.compile(r"hay ?fever", re.IGNORECASE)


@lru_cache(maxsize=1)
def conditions() -> tuple:
    try:
        with open(_PATH, encoding="utf-8") as handle:
            entries = json.load(handle)["conditions"]
    except (OSError, ValueError, KeyError) as error:
        logger.warning("Condition medicines unavailable: %s", error)
        return ()
    return tuple({**e, "pattern": re.compile(e["match"], re.IGNORECASE)} for e in entries)


def find(text: str) -> list[dict]:
    """The illnesses named or described in ``text``. A general one ("itch") gives way to a specific one ("ringworm")."""
    said = medicine_fit.without_denied(text)
    found = [e for e in conditions() if e["pattern"].search(said)]
    ids = {e["id"] for e in found}
    return [e for e in found if not ids & set(e["unless"])]


def options_for(entries: list[dict], told: str, profile: dict, pattern_ids=()) -> list[dict]:
    """The medicines for ``entries`` in the shape of the AI's suggestions: the specific ones first, then painkillers."""
    fever = bool(_FEVER.search(_NOT_FEVER.sub(" ", medicine_fit.without_denied(told))))
    age, chosen = profile.get("age"), {}
    for entry in entries:
        ruled_out = False
        for medicine in entry["medicines"]:
            key = medicine["ingredient"].lower()
            if fever and key in _NSAIDS:
                ruled_out = True
                continue
            if age is not None and age < medicine.get("min_age", 0):
                continue
            if medicine.get("if_ruled_out") and not ruled_out:
                continue
            if key in _NSAIDS and _NSAIDS & set(chosen) - {key}:
                continue                            # never two anti-inflammatory medicines together
            if ck.ingredient(key) and ck.check_ingredient(key, profile, list(pattern_ids))["status"] == "avoid":
                ruled_out = True
            chosen.setdefault(key, {
                "condition": entry["label"], "ingredient": medicine["ingredient"], "brands": [],
                "form": medicine.get("form"), "purpose": medicine["purpose"],
                "prescription_only": bool(medicine.get("prescription_only")), "source": entry["source"],
                "ask_first": medicine.get("ask_first")})
    specific = [o for key, o in chosen.items() if key not in _PAINKILLERS][:MAX_SPECIFIC]
    return specific + [o for key, o in chosen.items() if key in _PAINKILLERS]
