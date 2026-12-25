import functools
import re
from dataclasses import dataclass, field

from app.conversation import emergency_phrases


@dataclass
class SymptomAnalysis:
    confirmed: list[str] = field(default_factory=list)
    negated: list[str] = field(default_factory=list)
    suspected: list[str] = field(default_factory=list)
    duration: str | None = None
    clusters: list[str] = field(default_factory=list)
    emergency_signals: list[str] = field(default_factory=list)
    suspected_emergency_signals: list[str] = field(default_factory=list)
    insufficient_evidence: bool = True
    symptom_status: dict[str, str] = field(default_factory=dict)
    symptom_sequence: list[str] = field(default_factory=list)
    reported_food_context: list[str] = field(default_factory=list)


_LIMB_PARTS = ("hand", "hands", "wrist", "wrists", "finger", "fingers", "thumb", "arm", "arms", "elbow",
               "shoulder", "shoulders", "leg", "legs", "knee", "knees", "ankle", "ankles", "foot", "feet",
               "toe", "toes", "hip", "hips", "joint", "joints")

SYMPTOM_ALIASES = {
    "flu-like illness": ("flu", "influenza", "flu-like", "the flu"),
    "fever": ("fever", "high temperature", "temperature", "bukhar"),
    "headache": ("headache", "head pain", "migraine"),
    "body aches": ("body ache", "body aches", "body pain", "body pains", "muscle pain", "muscle aches"),
    "cough": ("cough", "coughing"),
    "sore throat": ("sore throat", "throat pain", "painful throat"),
    "sneezing": ("sneezing", "sneeze"),
    "nasal congestion": (
        "nasal congestion", "nasal blockage", "blocked nose", "nose is blocked",
        "stuffy nose", "congested nose",
    ),
    "runny nose": ("runny nose", "runnynose", "nasal discharge"),
    "nausea": ("nausea", "feeling sick", "nauseated"),
    "vomiting": ("vomit", "vomiting"),
    "diarrhea": ("diarrhea", "diarrhoea", "loose stools"),
    "abdominal pain": ("stomach pain", "abdominal pain", "cramps", "stomach ache"),
    "chest pain": (
        "chest pain", "crushing chest pain", "chest discomfort", "chest tightness",
        "chest pressure", "pain in my chest", "pain in chest",
        "pressure in my chest", "pressure in chest",
    ),
    "trouble breathing": (
        "trouble breathing", "difficulty breathing", "can't breathe",
        "cannot breathe", "shortness of breath",
    ),
    "rash": ("rash", "skin rash", "hives"),
    "itching": ("itching", "itchy", "itch"),
    "urinary burning": ("burning urination", "burning when urinating", "painful urination",
                        "burns when i pee", "burning when i pee", "burning when i urinate", "burning when peeing",
                        "stings when i pee", "hurts when i pee", "pain when i pee", "pain when peeing",
                        "burning when passing urine", "burning feeling when passing urine",
                        "pain when passing urine"),
    "fatigue": ("fatigue", "tired", "tiredness", "weak", "weakness", "lazy", "laziness"),
    "dizziness": ("dizzy", "dizziness", "lightheaded"),
    "blood in stool": ("blood in stool", "bloody stool", "bloody diarrhea"),
    "back pain": ("back pain", "backache", "back ache", "pain in my back", "lower back pain",
                  "my back hurts", "back is hurting"),
    "limb or joint pain": tuple(
        form.format(part=part)
        for part in _LIMB_PARTS
        for form in ("pain in my {part}", "pain in the {part}", "pain in {part}", "{part} pain",
                     "{part} hurts", "{part} hurt", "{part} is hurting", "{part} is painful", "{part} is sore",
                     "{part} aches", "{part} are hurting", "{part} are sore",
                     "sore {part}", "painful {part}", "aching {part}")
    ) + ("limb or joint pain", "joints hurt"),  # plain "joint pain" stays body aches (a dengue sign)
}

EMERGENCY_ALIASES = {
    "chest pain": (
        "chest pain", "crushing chest pain", "chest discomfort", "chest tightness",
        "chest pressure", "pain in my chest", "pain in chest",
        "pressure in my chest", "pressure in chest",
    ),
    "trouble breathing": (
        "trouble breathing", "difficulty breathing", "can't breathe",
        "cannot breathe", "shortness of breath",
    ),
    # NHS: call 999 for a sore throat with being unable to swallow or drooling.
    "being unable to swallow or drooling": (
        "can't swallow", "cannot swallow", "can not swallow", "unable to swallow", "drooling",
    ),
    "loss of consciousness": (
        "fainted", "fainting", "passed out", "unconscious",
        "loss of consciousness",
    ),
    "severe bleeding": ("severe bleeding", "bleeding heavily", "blood in vomit"),
    "confusion": ("confusion", "confused", "hard to wake", "unresponsive"),
    "stroke signs": ("face droop", "facial drooping", "one-sided weakness", "slurred speech"),
    "suicidal thoughts": ("suicidal", "kill myself", "want to die", "self-harm"),
    **emergency_phrases.LABELS,
}

CLUSTER_SYMPTOMS = {
    "respiratory": {
        "fever", "cough", "sore throat", "sneezing", "nasal congestion",
        "runny nose", "fatigue",
    },
    "pain_fever": {"fever", "headache", "body aches", "abdominal pain"},
    "gastrointestinal": {"nausea", "vomiting", "diarrhea", "abdominal pain"},
    "skin": {"rash", "itching"},
    "urinary": {"urinary burning"},
}

_NEGATION = re.compile(
    r"\b(?:no|not|never|without|denies?|don't|do not|doesn't|does not|"
    r"dont|doesnt|didnt|isnt|arent|havent|hasnt|wasnt|"
    r"didn't|did not|isn't|is not|aren't|are not|am not|hasn't|have not|"
    r"haven't|has not)\b",
    re.IGNORECASE,
)
_UNCERTAINTY = re.compile(
    r"\b(?:maybe|might|may|possibly|perhaps|could be|think i have|"
    r"think i might have|not sure if)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"[.!?;]|\b(?:but|however|although|yet)\b", re.IGNORECASE)


def _mention_status(clause: str, alias: str) -> str | None:
    alias_pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)
    status = None
    for match in alias_pattern.finditer(clause):
        prefix = clause[max(0, match.start() - 90):match.start()]
        words = re.findall(r"[a-z']+", prefix.lower())
        recent_prefix = " ".join(words[-6:])
        negation = list(_NEGATION.finditer(recent_prefix))
        negated = bool(negation)
        if negation:
            after_negation = recent_prefix[negation[-1].end():]
            if re.search(
                r"\b(?:i|we|you|he|she|they)\s+"
                r"(?:have|has|am|are|is|feel|feeling|experience|experiencing|"
                r"suffer|suffering)\b",
                after_negation,
            ):
                negated = False
        if negated:
            status = "negated"
        elif _UNCERTAINTY.search(recent_prefix):
            status = "suspected"
        else:
            status = "confirmed"
    return status


@functools.lru_cache(maxsize=None)
def _alias_pattern(alias: str) -> re.Pattern:
    # Cached: with several hundred aliases, re's own cache (512 entries) would be thrashed.
    return re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)


def _find_status(text: str, aliases: tuple[str, ...]) -> tuple[str | None, int | None]:
    matches = []
    start = 0
    for boundary in list(_CLAUSE_BREAK.finditer(text)) + [None]:
        end = boundary.start() if boundary else len(text)
        clause = text[start:end]
        for alias in aliases:
            pattern = _alias_pattern(alias)
            for match in pattern.finditer(clause):
                matches.append((start + match.start(), _mention_status(clause, alias)))
        start = boundary.end() if boundary else len(text)
    if not matches:
        return None, None
    _, status = max(matches, key=lambda match: match[0])
    return status, min(match[0] for match in matches)


def _extract_duration(text: str) -> str | None:
    match = re.search(
        r"\b(?:since\s+(?:last\s+)?(?:night|yesterday|today|this morning|"
        r"this afternoon|this evening)|"
        r"(?:from|for)\s+(?:last\s+)?(?:night|yesterday|today|this morning)|"
        r"for\s+\d+\s*(?:hours?|days?|weeks?|months?)|"
        r"yesterday|last night|today|this morning|this afternoon|this evening)\b",
        text,
    )
    if not match:
        return None
    duration = match.group(0).strip()
    if duration.startswith("for "):
        duration = duration[4:]
    return duration


def _extract_food_context(text: str) -> list[str]:
    contexts = []
    pattern = re.compile(
        r"\b(?:after|following)\s+(?:eating|having|consuming)"
        r"(?:\s+(?:a|an|the))?(?:\s+[^,.;!?]{1,60})?",
        re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        context = match.group(0).strip()
        context = re.split(
            r"\b(?:now|then|and then|i started|i have|i feel)\b",
            context,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        context = re.sub(r"\s+", " ", context)
        if context and context.lower() not in {item.lower() for item in contexts}:
            contexts.append(context)
    return contexts


_WEAK = r"(?:weak(?:ness|er)?|numb(?:ness)?|paraly[sz]ed|dead|no strength|no feeling|kamzor\w*|sunn?)"
_ARM_OR_LEG = r"(?:arm|leg|hand|foot)"
# The ways people describe a stroke, put into one of the phrases of EMERGENCY_ALIASES. The phrase stays where it
# was in the sentence, so "no" and "maybe" before it still count.
_SAME_MEANING = (
    (re.compile(rf"\b{_WEAK} (?:(?:in|on|of|down|along) )?(?:my |the )?(?:whole |entire )?(?:left|right|one|1) (?:side|half)\b(?: of (?:my |the )?body)?"),
     "one-sided weakness"),
    (re.compile(rf"\b(?:left|right|one|1) (?:side|half)(?: of (?:my |the )?(?:body|face))? (?:is |are |feels? |has gone |went |has become |ki )?(?:very |so |completely )?{_WEAK}\b"),
     "one-sided weakness"),
    (re.compile(rf"\b{_WEAK} in (?:my |the )?(?:left|right) {_ARM_OR_LEG}(?: and (?:my )?(?:left |right )?{_ARM_OR_LEG})?\b"),
     "one-sided weakness"),
    (re.compile(rf"\b(?:left|right) {_ARM_OR_LEG}(?: and (?:left |right )?{_ARM_OR_LEG})? (?:is |are |feels? |has gone |went |has become )(?:very |so |completely |suddenly )?{_WEAK}\b"),
     "one-sided weakness"),
    (re.compile(rf"\bsudden(?:ly)?\b(?=[^.!?]{{0,60}}\b(?:arm|leg|side|face)\b)[^.!?]{{0,40}}\b(?:{_WEAK}|(?:can(?:'t|not| not)|unable to) (?:lift|move|raise))\b"),
     "one-sided weakness"),
    (re.compile(r"\b(?:can(?:'t|not| not)|unable to) (?:lift|move|raise) (?:my )?(?:left |right |one )?(?:arm|leg|side)\b(?=[^.!?]*\bsudden)"),
     "one-sided weakness"),
    (re.compile(r"\b(?:face|mouth|smile) (?:is |has |looks |feels |has become )?(?:drooping|droopy|dropped|crooked|drooped)\b|\bdrooping (?:face|mouth)\b"
                r"|\bm(?:un|oo|u)n?h? (?:tera|terha|tedha)\b"), "face droop"),
    (re.compile(r"\bspeech (?:is |has become |has gone |became )?(?:slurred|slurring)\b|\bslurring\b"), "slurred speech"),
    (re.compile(r"\b(?:aik|ek) (?:taraf|side)\b[^.!?]{0,30}\b(?:kamzor\w*|sunn?|kaam nahi|kam nahi)\b"
                r"|\b(?:da(?:y|i)\w*|ba(?:y|i)\w*|seedh\w*|ult\w*) (?:hath|haath|bazu|baazu|tang|taang|pa?on)\b[^.!?]{0,20}\b(?:kaam nahi|kam nahi|kamzor\w*|sunn?)\b"),
     "one-sided weakness"),
    (re.compile(r"\bchest\b(?=[^.!?]*\b(?:sweat\w*|left arm|jaw)\b)[^.!?]{0,20}?\b(?:burn\w*|heav\w*|squeez\w*)\b"), "chest pain"),
    # "cramps" alone means the stomach; cramps of a leg or a muscle do not.
    (re.compile(r"\b(?:leg|muscle|calf|foot|hand|toe) cramps?\b|\bcramps? in (?:my |the |both )?(?:left |right )?(?:legs?|calf|calves|feet|foot|hands?|toes?|thighs?|muscles?)\b"),
     "muscle spasm"),
)


def in_known_words(text: str) -> str:
    if not emergency_phrases.NOT_NOW.search(text):
        for pattern, phrase in emergency_phrases.PATTERNS:
            text = pattern.sub(phrase, text)
    for pattern, phrase in _SAME_MEANING:
        text = pattern.sub(phrase, text)
    return text


def analyze_symptoms(text: str) -> SymptomAnalysis:
    normalized = in_known_words(re.sub(r"\s+", " ", (text or "").strip().lower().replace("\u2019", "'")))
    result = SymptomAnalysis()
    mentions = []

    for symptom, aliases in SYMPTOM_ALIASES.items():
        status, position = _find_status(normalized, aliases)
        if status:
            result.symptom_status[symptom] = status
            if status == "confirmed":
                result.confirmed.append(symptom)
            elif status == "negated":
                result.negated.append(symptom)
            else:
                result.suspected.append(symptom)
            if position is not None:
                mentions.append((position, symptom))

    for label, aliases in EMERGENCY_ALIASES.items():
        status, position = _find_status(normalized, aliases)
        if status == "confirmed":
            result.emergency_signals.append(label)
        elif status == "suspected":
            result.suspected_emergency_signals.append(label)
        if status:
            result.symptom_status.setdefault(label, status)
            if position is not None:
                mentions.append((position, label))

    result.confirmed = [
        symptom for symptom, status in result.symptom_status.items()
        if status == "confirmed"
    ]
    result.negated = [
        symptom for symptom, status in result.symptom_status.items()
        if status == "negated"
    ]
    result.suspected = [
        symptom for symptom, status in result.symptom_status.items()
        if status == "suspected"
    ]
    result.symptom_sequence = list(dict.fromkeys(
        symptom for _, symptom in sorted(mentions, key=lambda mention: mention[0])
    ))
    result.duration = _extract_duration(normalized)
    result.reported_food_context = _extract_food_context(normalized)

    for cluster, members in CLUSTER_SYMPTOMS.items():
        if set(result.confirmed) & members:
            result.clusters.append(cluster)

    result.insufficient_evidence = len(result.confirmed) < 2 and not (
        {"vomiting", "diarrhea", "urinary burning", "rash", "itching"}
        & set(result.confirmed)
    )
    return result


def analyze_conversation(messages: list[str], prior_context=None) -> SymptomAnalysis:
    """Combine user reports while allowing a later correction to update status."""
    combined = SymptomAnalysis()
    prior_context = prior_context if isinstance(prior_context, dict) else {}
    prior_status = prior_context.get("symptom_status")
    status_by_symptom = prior_status.copy() if isinstance(prior_status, dict) else {}
    emergency_statuses = {
        label: status_by_symptom[label]
        for label in EMERGENCY_ALIASES
        if label in status_by_symptom
    }
    prior_sequence = prior_context.get("symptom_sequence")
    sequence = list(prior_sequence) if isinstance(prior_sequence, list) else []
    prior_foods = prior_context.get("reported_food_context")
    foods = list(prior_foods)[-5:] if isinstance(prior_foods, list) else []
    prior_duration = prior_context.get("duration")
    combined.duration = prior_duration if isinstance(prior_duration, str) else None

    for message in messages:
        analysis = analyze_symptoms(message)
        status_by_symptom.update(analysis.symptom_status)
        known = in_known_words((message or "").lower().replace("\u2019", "'"))
        for label, aliases in EMERGENCY_ALIASES.items():
            status, _ = _find_status(known, aliases)
            if status:
                emergency_statuses[label] = status
        for symptom in analysis.symptom_sequence:
            if symptom not in sequence:
                sequence.append(symptom)
        for context in analysis.reported_food_context:
            if context not in foods:
                foods.append(context)
        if analysis.duration:
            combined.duration = analysis.duration

    combined.symptom_status = status_by_symptom
    combined.confirmed = [
        symptom for symptom, status in status_by_symptom.items()
        if status == "confirmed"
    ]
    combined.negated = [
        symptom for symptom, status in status_by_symptom.items()
        if status == "negated"
    ]
    combined.suspected = [
        symptom for symptom, status in status_by_symptom.items()
        if status == "suspected"
    ]
    combined.symptom_sequence = sequence
    combined.reported_food_context = foods

    combined.emergency_signals = [
        label for label, status in emergency_statuses.items()
        if status == "confirmed"
    ]
    combined.suspected_emergency_signals = [
        label for label, status in emergency_statuses.items()
        if status == "suspected"
    ]
    for cluster, members in CLUSTER_SYMPTOMS.items():
        if set(combined.confirmed) & members:
            combined.clusters.append(cluster)
    combined.insufficient_evidence = len(combined.confirmed) < 2 and not (
        {"vomiting", "diarrhea", "urinary burning", "rash", "itching"}
        & set(combined.confirmed)
    )
    return combined
