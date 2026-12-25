"""What the consultation learned from data/scenarios.txt (see app.training.train_models).

The dialogues show how a Pakistani GP opens a visit, which question follows which complaint and how the
answer sounds. That knowledge is used in two ways: matching dialogues are given to the language model as
examples of manner and question choice, and without the language model the learned questions are asked
directly. The dialogues are not clinical evidence and never decide a diagnosis, urgency or a medicine.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os

from app.ai import symptom_model
from app.clinical import warning_signs
from app.conversation import symptom_tracker

LEARNED_LIMIT = 2          # learned questions per consultation when the language model is not available

# Tracker symptoms that identify a scenario topic: all of the first set, any of the second.
_TOPIC_SYMPTOMS = {
    "urinary tract infection": ({"urinary burning"}, set()),
    "gastroenteritis": (set(), {"diarrhea", "vomiting"}),
    "dengue": ({"fever"}, {"body aches", "limb or joint pain"}),
    "common cold": (set(), {"runny nose", "cough", "throat discomfort", "cold symptoms", "flu-like illness",
                            "nasal congestion", "sneezing"}),
    "migraine": ({"headache"}, {"nausea", "light sensitivity"}),
}


@functools.lru_cache(maxsize=1)
def _topics() -> dict[str, dict]:
    try:
        with open(os.path.join(symptom_model.MODELS_DIR, "scenario_knowledge.json"), encoding="utf-8") as handle:
            return {t["condition"]: t for t in json.load(handle)["topics"]}
    except (OSError, ValueError, KeyError):
        return {}


def topics_for(symptoms, text: str = "") -> list[dict]:
    """Scenario topics that fit the current symptoms, else the classifier's reading of the patient's words."""
    present = set(symptoms or [])
    names = [name for name, (every, some) in _TOPIC_SYMPTOMS.items()
             if every <= present and (not some or some & present) and (every or some & present)]
    if not names and text:
        names = [m["condition"] for m in symptom_model.classify_complaint(text)[:1]]
    return [_topics()[n] for n in names if n in _topics()]


def examples_for(symptoms, text: str = "", limit: int = 2) -> list[dict]:
    """Short example dialogues for the language model."""
    out = []
    for topic in topics_for(symptoms, text)[:limit]:
        exchanges = [{"doctor": q["text"], "patient": q["example_answer"]}
                     for q in topic["questions"] if q.get("example_answer")]
        out.append({"patient_opening": topic["complaints"][0], "exchanges": exchanges[:3]})
    return out


def _known_or_risky(text: str, record: dict) -> bool:
    """Skip a scenario question the warning-sign rules ask themselves, or one already answered."""
    lowered = text.lower()
    if warning_signs.detect(lowered) or any(w in lowered for w in ("blood", "bleeding", "breathing", "weakness")):
        return True
    return any(m.key in (record.get("symptoms") or {}) and m.key != "headache"
               for m in symptom_tracker.find_mentions(lowered))


def next_question(record: dict, learned: dict, text: str = "") -> dict | None:
    """The next learned question: from the matching scenario first, then the trained symptom model."""
    if len(learned) >= LEARNED_LIMIT or os.getenv("ANNA_LEARNED_QUESTIONS", "1").strip() == "0":
        return None
    present = [k for k, e in (record.get("symptoms") or {}).items() if e.get("status") == "present"]
    asked = set(record.get("asked") or [])
    found = None
    for topic in topics_for(present, text):
        for question in topic["questions"]:
            qid = "learned:s" + hashlib.sha256(question["text"].encode("utf-8")).hexdigest()[:8]
            if qid not in asked and not _known_or_risky(question["text"], record):
                found = (qid, question["text"], "how a doctor follows up this complaint in the scenario dialogues")
                break
        if found:
            break
    if not found:
        done = {q.split(":", 1)[1] for q in asked if q.startswith("learned:E_")}
        if any("similar symptoms" in item.get("q", "") for item in learned.values()):
            done.add("E_41")                    # the scenarios already asked about contact with ill people
        best = symptom_model.next_question(symptom_model.answers_from(record, learned), done)
        if not best:
            return None
        found = (f"learned:{best['feature']}", best["text"], "which of the remaining possibilities fits better")
    qid, wording, addresses = found
    return {"id": qid, "kind": "learned", "symptoms": [], "text": wording, "required": False,
            "reason": {"addresses": addresses, "affects": ["assessment"], "tier": "assessment",
                       "why": "Learned from example consultations and open patient data."}}
