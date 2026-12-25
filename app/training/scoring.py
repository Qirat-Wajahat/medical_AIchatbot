"""Small scoring helpers shared by the evaluation scripts and the tests. They need no extra packages."""
import math
import re

from app.ai import symptom_model

# Wording that only an emergency reply contains.
ALARM = re.compile(r"needs urgent attention|can be a medical emergency|call your local emergency number now|"
                   r"This could be an emergency|poison (?:control|centre|center)")


def wilson(right: int, total: int) -> list[float]:
    """95% confidence interval of a share."""
    z, p = 1.96, right / total
    middle, spread = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [round((middle - spread) / (1 + z * z / total), 3), round((middle + spread) / (1 + z * z / total), 3)]


def complaint_ranking(text: str) -> list[tuple[str, float]]:
    """All conditions with the app's own model, without its confidence threshold."""
    model = symptom_model._load("complaint_model.json")
    kept = model["threshold"]
    model["threshold"] = 0
    try:
        found = symptom_model.classify_complaint(text, limit=len(model["classes"]))
    finally:
        model["threshold"] = kept
    return [(m["condition"], m["score"]) for m in found]
