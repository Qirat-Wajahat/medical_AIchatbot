"""The project's own trained models: likely conditions and the most informative next question.

Two small models, trained by ``app.training.train_models`` and stored as JSON in data/models:

* ``classify_complaint(text)``: the patient's own words -> similar conditions (23 classes, Gretel dataset and
  scenarios.txt). Covers dengue, malaria, typhoid, urinary infection, migraine and similar.
* ``rank_conditions(answers)`` / ``next_question(answers)``: naive Bayes over 49 conditions (DDXPlus), which
  updates with each yes/no answer and picks the question that best separates what is left.

Neither has been validated on real patients. Their output is shown as possibilities to discuss with a doctor,
and never decides urgency, warning signs or medicine safety.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import unicodedata

from app import ROOT_DIR

MODELS_DIR = os.path.join(ROOT_DIR, "data", "models")

# symptom_tracker key -> model feature. Pain sites are grouped from DDXPlus's 165 body locations.
TRACKER_EVIDENCE = {
    "fever": "E_91", "chills": "E_94", "cough": "E_201", "throat discomfort": "E_97", "swollen glands": "E_9",
    "runny nose": "E_181", "nasal congestion": "E_181", "body aches": "E_144", "fatigue": "E_89",
    "nausea": "E_148", "vomiting": "E_211", "diarrhea": "E_51", "dizziness": "E_76", "rash": "E_129",
    "trouble breathing": "E_66", "loss of appetite": "E_161", "itching": "itching", "headache": "pain:head",
    "ear pain": "pain:ear", "chest pain": "pain:chest", "abdominal pain": "pain:belly", "back pain": "pain:back",
    "limb or joint pain": "pain:limb",
}

# Questions the model may ask. Danger signs are left out on purpose: the warning-sign rules ask those.
QUESTIONS = {
    "E_77": "Are you coughing up phlegm that is coloured, or more than usual?",
    "E_182": "Is there any yellow or green discharge from your nose?",
    "E_103": "Have you lost your sense of smell?",
    "E_169": "Is your nose or the back of your throat itchy?",
    "E_170": "Are your eyes very itchy?",
    "E_127": "Are your eyes watering more than usual?",
    "E_212": "Has your voice become hoarse or deeper?",
    "E_203": "Do you get intense fits of coughing?",
    "E_214": "Do you hear a wheezing sound when you breathe out?",
    "E_220": "Does the pain get worse when you take a deep breath?",
    "E_173": "Do you get a burning feeling that rises from your stomach towards your throat, or a bitter taste?",
    "E_215": "Do your symptoms get worse after eating?",
    "E_217": "Is it worse when you lie down and better when you sit up?",
    "E_216": "Does the pain get worse when you move?",
    "E_218": "Does physical effort bring it on, and does rest ease it?",
    "E_219": "Are your symptoms worse at night?",
    "E_50": "Have you been sweating much more than usual?",
    "E_155": "Have you felt your heart racing or beating irregularly?",
    "E_162": "Have you lost weight without trying in the last few months?",
    "E_30": "Does your belly feel bloated or swollen?",
    "E_206": "Do you have painful sores or ulcers in your mouth?",
    "E_41": "Has anyone around you had similar symptoms in the last two weeks?",
    "E_79": "Do you smoke?",
    "E_124": "Have you ever had asthma or used an inhaler?",
    "E_226": "Do you tend to get allergies, such as hay fever or eczema?",
    "E_116": "Did you have a cold in the two weeks before this started?",
    "E_16": "Have you been feeling anxious?",
}

# Plain names for conditions whose dataset name a patient would not recognise.
PLAIN_NAMES = {
    "URTI": "common cold or other upper respiratory infection", "GERD": "acid reflux",
    "Viral pharyngitis": "viral sore throat", "Acute laryngitis": "laryngitis",
    "Acute otitis media": "middle ear infection", "Allergic sinusitis": "allergic sinusitis (hay fever)",
    "Acute rhinosinusitis": "sinus infection", "Chronic rhinosinusitis": "long-lasting sinus inflammation",
    "Bronchospasm / acute asthma exacerbation": "asthma flare-up",
    "Acute COPD exacerbation / infection": "COPD flare-up", "Influenza": "flu", "SLE": "lupus",
    "Larygospasm": "laryngospasm", "gastroesophageal reflux disease": "acid reflux",
    "gastroenteritis": "gastroenteritis (stomach infection)", "hypertension": "high blood pressure",
    "bronchial asthma": "asthma", "dengue": "dengue fever", "typhoid": "typhoid fever",
}

_GROUPS = (
    ("pain:head", re.compile(r"^(?:top of the head|back of head|forehead|temple|occiput)")),
    ("pain:ear", re.compile(r"^ear\b")),
    ("pain:chest", re.compile(r"chest|^breast")),
    ("pain:belly", re.compile(r"^(?:belly|epigastric|hypochondrium|iliac|flank|pubis)")),
    ("pain:back", re.compile(r"spine|scapula|renal fossa|coccyx|trapezius")),
    ("pain:limb", re.compile(r"shoulder|bicep|tricep|forearm|elbow|wrist|hand|palm|finger|thumb|thigh|knee|calf|"
                             r"tibia|ankle|foot|heel|sole|toe|hip|popliteal")),
)


def pain_features(codes, evidences: dict) -> set[str]:
    """Pain-site groups in one DDXPlus patient's evidence codes (used in training)."""
    found = set()
    for code in codes:
        if code.startswith("E_55_@_"):
            place = evidences["E_55"]["value_meaning"].get(code[7:], {}).get("en", "")
            found |= {name for name, pattern in _GROUPS if pattern.search(place)}
    return found


@functools.lru_cache(maxsize=None)
def _load(name: str) -> dict | None:
    try:
        with open(os.path.join(MODELS_DIR, name), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None                    # the consultation works without the models


def plain_name(condition: str) -> str:
    return PLAIN_NAMES.get(condition, condition[:1].lower() + condition[1:]
                           if condition[1:2].islower() else condition)


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", (text or "").lower()).encode("ascii", "ignore").decode()
    return re.findall(r"\b\w\w+\b", text)


def classify_complaint(text: str, limit: int = 3) -> list[dict]:
    """Conditions whose descriptions resemble the patient's own words, best first. Empty when the model is not
    confident enough to be useful (threshold chosen on training data)."""
    model = _load("complaint_model.json")
    counts: dict[str, int] = {}
    for token in _tokens(text):
        if model and token in model["terms"]:
            counts[token] = counts.get(token, 0) + 1
    if len(counts) < 3:
        return []
    values = {t: (1 + math.log(n)) * model["terms"][t][0] for t, n in counts.items()}
    norm = math.sqrt(sum(v * v for v in values.values()))
    scores = list(model["intercept"])
    for term, value in values.items():
        for i, weight in enumerate(model["terms"][term][1:]):
            scores[i] += weight * value / norm
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    ranked = sorted(zip(model["classes"], (e / total for e in exps)), key=lambda p: -p[1])
    if ranked[0][1] < model["threshold"]:
        return []
    return [{"condition": c, "name": plain_name(c), "score": round(p, 3)} for c, p in ranked[:limit] if p >= 0.05]


def answers_from(record: dict, learned: dict | None = None) -> dict[str, bool]:
    """Model features known from the symptom record and from earlier answers to the model's questions."""
    answers: dict[str, bool] = {}
    for key, entry in (record.get("symptoms") or {}).items():
        feature = TRACKER_EVIDENCE.get(key)
        if not feature:
            continue
        if entry.get("status") == "present":
            answers[feature] = True
        elif entry.get("status") == "denied":
            answers.setdefault(feature, False)
    for question_id, item in (learned or {}).items():
        if question_id in QUESTIONS and item.get("answer") in ("yes", "no"):
            answers[question_id] = item["answer"] == "yes"
    return answers


def _posterior(model: dict, answers: dict[str, bool]) -> list[float]:
    scores = [c["prior"] for c in model["conditions"]]
    for feature, yes in answers.items():
        for i, p in enumerate(model["features"].get(feature) or ()):
            scores[i] += math.log(min(max(p if yes else 1 - p, 1e-6), 1))
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def rank_conditions(answers: dict[str, bool], limit: int = 5) -> list[dict]:
    """The DDXPlus conditions that best explain the answers. Needs two symptoms or more to say anything."""
    model = _load("symptom_model.json")
    if not model or sum(answers.values()) < 2:
        return []
    ranked = sorted(zip(model["conditions"], _posterior(model, answers)), key=lambda p: -p[1])
    return [{"condition": c["name"], "name": plain_name(c["name"]), "score": round(p, 3), "severity": c["severity"]}
            for c, p in ranked[:limit] if p >= 0.05]


def _entropy(values) -> float:
    total = sum(values)
    return -sum(v / total * math.log(v / total) for v in values if v > 0) if total else 0.0


def next_question(answers: dict[str, bool], asked=()) -> dict | None:
    """The question whose answer is expected to narrow the possibilities most, or None when none would help."""
    model = _load("symptom_model.json")
    if not model or not any(answers.values()):
        return None
    post = _posterior(model, answers)
    now, best = _entropy(post), None
    for feature, text in QUESTIONS.items():
        p1 = model["features"].get(feature)
        if not p1 or feature in answers or feature in asked:
            continue
        yes = [q * p for q, p in zip(post, p1)]
        no = [q * (1 - p) for q, p in zip(post, p1)]
        gain = now - sum(yes) * _entropy(yes) - sum(no) * _entropy(no)
        if best is None or gain > best["gain"]:
            best = {"feature": feature, "text": text, "gain": gain}
    return best if best and best["gain"] >= 0.08 else None


# Not named to a patient on the strength of a statistical match alone: these need a doctor's judgement first.
_SENSITIVE = re.compile(r"HIV|Ebola|Chagas|neoplasm|Tuberculosis|SLE|Sarcoidosis|Myasthenia|Guillain", re.IGNORECASE)


def possibilities(text: str, answers: dict[str, bool]) -> dict:
    """What the consultation card may show: {"names": [...], "needs_examination": bool}. A serious or
    sensitive match is not named; it only adds the advice to have a doctor check for less common causes."""
    ranked = [m for m in classify_complaint(text) if m["score"] >= 0.15]
    ranked += [m for m in rank_conditions(answers) if m["score"] >= 0.15]
    names, serious = [], False
    for match in ranked:
        if match.get("severity", 5) <= 2 or _SENSITIVE.search(match["condition"]):
            serious = True
        elif match["name"] not in names:
            names.append(match["name"])
    return {"names": names[:4], "needs_examination": serious}
