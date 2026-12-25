"""A second pair of eyes for emergencies: a small trained classifier behind the phrase rules.

``conversation/emergency_phrases`` catches known wording and always acts first. This model (logistic regression on words
and letter groups, trained by ``app.training.train_models``) scores what the rules did not recognise, such as "he turned
grey and stopped answering me". It can only add caution: it never cancels an alarm or decides that something is harmless.
Its training messages are synthetic, and it has not been tested on real patients."""
import functools
import json
import math
import os
import re
import unicodedata

from app import ROOT_DIR

MODEL_FILE = os.path.join(ROOT_DIR, "data", "models", "emergency_model.json")


@functools.lru_cache(maxsize=1)
def _load() -> dict | None:
    try:
        with open(MODEL_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None                               # the phrase rules work without it


def clean(text: str) -> str:
    text = (text or "").lower().replace("\u2019", "'")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def words(text: str) -> list[str]:
    return re.findall(r"\b\w\w+\b", clean(text))


def letter_groups(text: str) -> list[str]:
    """Groups of 3 to 5 letters inside each word, so "breathng" still resembles "breathing"."""
    groups = []
    for word in clean(text).split():
        word = f" {word} "
        for size in (3, 4, 5):
            groups += [word[i:i + size] for i in range(max(len(word) - size + 1, 1))]
            if len(word) <= size:
                break
    return groups


def _part(tokens: list[str], table: dict) -> float:
    counts: dict[str, int] = {}
    for token in tokens:
        if token in table:
            counts[token] = counts.get(token, 0) + 1
    values = {t: (1 + math.log(n)) * table[t][0] for t, n in counts.items()}
    norm = math.sqrt(sum(v * v for v in values.values()))
    return sum(v / norm * table[t][1] for t, v in values.items()) if norm else 0.0


def score(text: str) -> float:
    """0 to 1: how much the message resembles the emergency examples. 0 without a model or with too little text."""
    model = _load()
    if not model or len(words(text)) < 3:
        return 0.0
    total = model["intercept"] + _part(words(text), model["words"]) + _part(letter_groups(text), model["letters"])
    return 1 / (1 + math.exp(-total))


def looks_urgent(text: str) -> bool:
    model = _load()
    return bool(model) and score(text) >= model["threshold"]
