"""Loads the synthetic practice messages in data/training/, cleaned, without anything close to a test message."""
import json
import os
import re

from app import ROOT_DIR

TRAINING = os.path.join(ROOT_DIR, "data", "training")
EVALUATION = os.path.join(ROOT_DIR, "data", "evaluation")
# Generated messages that a read-through found meaningless or not clearly an emergency (matched on their start).
REJECTED = (
    "bhai ki taraf ki band", "khushi ki dhadkan", "bhukh nahi lagi", "heart skipping beats", "sudden drop in spike",
    "aww, meri bhabi", "bhai, accident in kitchen", "mere brother injured", "mere daughter injured", "baba ka khudaa",
    "aam aadmi ke ghar", "ghar ke naal", "bhai ne gas stove", "bhai ke khud se koi chemical", "mama ne khud se 2 goli",
    "baba ka dard ka saath khud", "bhai ka dard ka saath 10 minute pehle gas", "mum ke saath koi chemical spill hua, ab unke haath se roshni",
    "dada ji ke saath koi chemical leak", "pregancy 1mo", "acute pain epigastric", "severe cramp lower left", "severe pain after eating",
    "i'm having trouble breathing when i cough", "acute stomach pain lower left", "wife 7th mo sudden swelling",
)
# Descriptions of these conditions can be urgent (short of breath, swollen face). Messages about all other conditions
# also teach the emergency detector what an ordinary illness sounds like.
CAN_BE_URGENT = {"bronchial asthma", "pneumonia", "drug reaction", "dengue"}


def read(*parts):
    with open(os.path.join(ROOT_DIR, "data", *parts), encoding="utf-8") as handle:
        return json.load(handle)


def _key(text: str) -> str:
    """Two messages that differ only in numbers, relatives or punctuation count as the same."""
    text = re.sub(r"\b(?:bhai|behan|mama|mum|mummy|ammi|baba|abbu|papa|dad|dada ji|dadi|brother|sister|aye|ala)\b|[\d\W_]+", " ", text.lower())
    return " ".join(text.split())


def _grams(text: str) -> set:
    text = _key(text)
    return {text[i:i + 4] for i in range(max(len(text) - 3, 1))}


def _clean(rows: list[dict], test_texts: list[str]) -> list[dict]:
    tests, seen, out = [_grams(t) for t in test_texts], set(), []
    for row in rows:
        text = re.sub(r"^[A-Z][a-z]+: ", "", row["text"].strip())
        key, grams = _key(text), _grams(text)
        if len(key) < 4 or key in seen or text.lower().startswith(REJECTED):
            continue
        if any(len(grams & t) / len(grams | t) > 0.6 for t in tests):
            continue                                                # too close to a test message
        seen.add(key)
        out.append({"text": text, "label": row["label"]})
    return out


def emergencies(ordinary: list[tuple[str, str]] = ()) -> list[dict]:
    """Messages for the emergency detector. ``ordinary``: (text, condition) pairs from the complaint dataset."""
    generated = read("training", "chat_messages.json")
    tests = [r["text"] for name in ("emergencies.json", "chat_complaints.json") for r in read("evaluation", name)["rows"]]
    described = [(r["text"], r["label"]) for r in generated["conditions"]] + list(ordinary)
    minor = [{"text": text, "label": "not_emergency"} for text, name in described if name not in CAN_BE_URGENT]
    return _clean(generated["emergency"] + read("training", "contrast_messages.json")["emergency"] + minor, tests)


def complaints() -> list[dict]:
    tests = [r["text"] for r in read("evaluation", "chat_complaints.json")["rows"]]
    return _clean(read("training", "chat_messages.json")["conditions"], tests)
