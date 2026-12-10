"""Structured symptom record for one conversation.

The record lives in the Flask session (plain dicts/lists, JSON-serialisable) and
is updated turn by turn from what the user says. It never stores the whole
conversation, never infers a diagnosis, and keeps the user's own words next to
the normalised symptom name.

    record = {
      "symptoms": {key: {...}},  # one entry per normalised symptom (no duplicates)
      "asked":    [question ids already asked],
      "pending":  {"id", "kind", "symptoms": [keys], "text"} | None,
      "advice":   [advice ids already given],
      "turn":     int,
    }

Each symptom entry:
    label          normalised name shown to the user ("throat discomfort")
    terms          the user's own wording, in order ("abrasion in my throat", ...)
    description    the user's latest description, if it differs from the label
    status         present | past | resolved | denied | possible
    onset          user-supplied timing ("last night"), or None
    progression    worse | better | same | None
    severity       mild | moderate | severe | "N/10" | None
    self_described True when the user named a condition ("flu"), not a symptom
    warning        None | "no" | "yes"   (answer to the safety question)
    added_turn     turn number when first recorded
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from services.symptom_analyzer import _NEGATION, _UNCERTAINTY

# ---------------------------------------------------------------- vocabulary

# key -> (label, area, self_described, patterns). Longer / more specific patterns
# first; every pattern is matched on lower-cased, typo-normalised text.
_LEXICON = {
    "flu-like illness": ("flu-like symptoms", None, True, (
        r"flu-like symptoms?", r"flu-like", r"influenza", r"(?:the |a )?flu\b",
    )),
    "cold symptoms": ("cold symptoms", None, True, (
        r"(?:a|the) (?:common |bad |head )?cold\b(?! (?:water|weather|drinks?|food|hands?|feet))",
    )),
    "fever": ("fever", None, False, (
        r"high temperature", r"(?:a |my )?temperature\b", r"feverish", r"fever", r"bukhar",
    )),
    "throat discomfort": ("throat discomfort", "throat", False, (
        r"(?:sore|scratchy|itchy|irritated|dry|raw|painful|burning) throat",
        r"(?:pain|irritation|abrasion|scratch(?:iness|ing)?|soreness|burning|itch(?:iness|ing)?|"
        r"tightness|discomfort|rawness|dryness|tickle) (?:in|of|at) (?:my |the )?throat",
        r"throat (?:pain|ache|irritation|soreness|discomfort|abrasion)",
        r"(?:my )?throat (?:is |feels |has been |keeps )?(?:sore|scratchy|itchy|irritated|dry|"
        r"raw|burning|hurting|hurts|painful|aching|tight)",
        r"(?:it )?hurts to swallow", r"pain (?:when|while) swallowing",
        r"(?:also |and )?my throat\b",
    )),
    "cough": ("cough", None, False, (r"dry cough", r"wet cough", r"cough(?:ing|s)?\b",)),
    "headache": ("headache", "head", False, (
        r"migraine", r"head ?aches?", r"pain in (?:my |the )?head",
        r"(?:my )?head (?:is |feels |has been )?(?:hurting|hurts|pounding|aching|throbbing|heavy)",
    )),
    "runny nose": ("runny nose", "nose", False, (r"runny nose", r"running nose", r"nasal discharge",
                                                  r"nose (?:is )?running")),
    "nasal congestion": ("blocked nose", "nose", False, (
        r"nasal congestion", r"blocked nose", r"stuffy nose", r"congested nose",
        r"nose (?:is |feels )?(?:blocked|stuffy|congested)",
    )),
    "sneezing": ("sneezing", None, False, (r"sneez(?:ing|es|e)\b",)),
    "body aches": ("body aches", "body", False, (
        r"body ?(?:aches?|pains?)", r"muscle (?:pain|aches?)", r"aching (?:muscles|body|all over)",
        r"pain all over(?: my body)?", r"joint pains?",
        r"(?:my )?body (?:is |feels )?(?:aching|hurts|sore|painful)",
    )),
    "chills": ("chills", None, False, (r"chills", r"shivering", r"shivers")),
    "fatigue": ("tiredness", None, False, (
        r"fatigue", r"exhausted", r"tired(?:ness)?", r"weak(?:ness)?\b", r"lazy", r"laziness",
        r"no energy", r"low energy",
    )),
    "nausea": ("nausea", None, False, (r"nause(?:a|ous|ated)", r"feel(?:ing)? like (?:throwing up|vomiting)",
                                         r"queasy")),
    "vomiting": ("vomiting", None, False, (r"vomit(?:ing|ed)?", r"throwing up", r"threw up")),
    "diarrhea": ("diarrhea", None, False, (r"diarrh(?:o)?ea", r"loose stools?", r"loose motions?")),
    "abdominal pain": ("stomach pain", "stomach", False, (
        r"(?:stomach|abdominal|tummy|belly) (?:pain|ache|cramps?)", r"stomach ?ache", r"cramps",
        r"(?:my )?(?:stomach|tummy|belly) (?:is |feels )?(?:hurting|hurts|aching|painful|upset)",
    )),
    "dizziness": ("dizziness", None, False, (r"dizz(?:y|iness)", r"light-?headed", r"vertigo")),
    "rash": ("rash", "skin", False, (r"(?:skin )?rash(?:es)?", r"hives")),
    "itching": ("itching", "skin", False, (r"itch(?:ing|y)?\b(?! throat)",)),
    "ear pain": ("ear pain", "ear", False, (r"ear ?ache", r"ear (?:pain|infection)",
                                             r"(?:my )?ears? (?:is |are )?(?:hurting|hurts|aching)")),
    "back pain": ("back pain", "back", False, (r"back ?pain", r"backache",
                                                r"(?:my )?back (?:is )?(?:hurting|hurts|aching)")),
    "loss of appetite": ("loss of appetite", None, False, (r"(?:no|loss of|lost (?:my )?)appetite",
                                                           r"not hungry")),
    "urinary burning": ("burning when urinating", None, False, (
        r"burning (?:when|while) (?:urinating|peeing)", r"painful urination", r"burning urination",
        r"it burns when i pee",
    )),
    "chest pain": ("chest pain", "chest", False, (
        r"chest (?:pain|tightness|pressure|discomfort)", r"pain in (?:my |the )?chest",
        r"(?:my )?chest (?:is |feels )?(?:hurting|hurts|tight|painful)",
    )),
    "trouble breathing": ("trouble breathing", None, False, (
        r"(?:trouble|difficulty|problems?) breathing", r"short(?:ness)? of breath",
        r"can(?:no|')t breathe", r"hard to breathe", r"breathless",
    )),
}
_COMPILED = {
    key: [re.compile(rf"(?<![\w-]){pattern}") for pattern in spec[3]]
    for key, spec in _LEXICON.items()
}

# Safety question per symptom: (question, "urgent" when a yes means emergency care).
_WARNING_QUESTIONS = {
    "throat discomfort": "Are you having any difficulty swallowing or breathing?",
    "cough": "Are you having any trouble breathing or chest pain?",
    "flu-like illness": "Are you having any trouble breathing or chest pain?",
    "headache": "Is it a sudden, severe headache, or do you have a stiff neck or confusion?",
    "abdominal pain": "Is the pain severe, or have you noticed any blood in your vomit or stool?",
    "vomiting": "Have you noticed any blood, or are you unable to keep fluids down?",
    "diarrhea": "Have you noticed any blood in your stool, or signs of dehydration such as very little urine?",
    "dizziness": "Have you fainted, or do you have chest pain or trouble breathing?",
    "rash": "Is there any swelling of your face, lips or tongue, or any difficulty breathing?",
    "urinary burning": "Do you also have a fever or pain in your back or side?",
}

# ---------------------------------------------------------------- message cues

_CLAUSE_BREAK = re.compile(r"[.!?;,]|\b(?:but|however|although|and then)\b")
_ONSET = re.compile(
    r"\b(?:since|from)\s+(?P<a>(?:last|this|yesterday|today|the)\s*\w*(?:\s+(?:morning|night|evening|"
    r"afternoon|week))?|\w+day|\d+\s*(?:days?|hours?|weeks?)(?:\s+ago)?)"
    r"|\b(?:started|began|begun|start|begin)\s+(?P<b>(?:last|this)\s+\w+|yesterday|today|"
    r"\d+\s*(?:days?|hours?|weeks?)\s+ago|a (?:few|couple of) (?:days|hours) ago|on \w+day)"
    r"|\bfor\s+(?P<c>(?:the (?:past|last)\s+)?(?:\d+|a|one|two|three|four|five|a few|a couple of|several)"
    r"\s+(?:days?|hours?|weeks?|months?))"
    r"|(?P<d>(?:\d+|one|two|three|four|five|a few|a couple of)\s+(?:days?|hours?|weeks?)\s+ago)"
    r"|^(?P<e>(?:yesterday|last night|this morning|today|this afternoon|this evening|last week|"
    r"tonight|this week))\b")
_UNKNOWN_ONSET = re.compile(r"\b(?:not sure|don't know|dont know|can't remember|no idea)\b")
_WORSE = re.compile(r"\b(?:worse|worsening|getting bad|more (?:painful|severe)|increasing|spreading)\b")
_BETTER = re.compile(r"\b(?:better|improving|improved|easing|going down|less (?:painful|severe))\b")
_SAME = re.compile(r"\b(?:same|no change|unchanged|not changed|hasn't changed|not (?:getting |any )?"
                   r"(?:much )?worse|about the same|staying the same|steady)\b")
_STILL = re.compile(r"\b(?:still|continues|continuing|ongoing|persist\w*|hasn't gone|haven't gone|"
                    r"not gone|keeps? coming back)\b")
_RESOLVED = re.compile(
    r"\b(?:gone(?: now| away)?|went away|has stopped|have stopped|stopped|resolved|cleared up|"
    r"recovered|no longer|not anymore|anymore|disappeared|over it|it's over|fine now)\b")
_SEVERITY = re.compile(
    r"\b(?P<n>\d{1,2})\s*(?:/|out of)\s*10\b"
    r"|\b(?P<mild>mild|mildly|slight(?:ly)?|a (?:little|bit)|not (?:too|very|that) bad|minor)\b"
    r"|\b(?P<moderate>moderate|medium|quite bad|fairly bad)\b"
    r"|\b(?P<severe>severe|very bad|really bad|terrible|unbearable|extreme|intense|excruciating|"
    r"worst)\b")
_CORRECTION = re.compile(
    r"^(?:actually|sorry|i mean|correction|wait|to be clear|let me correct)\b|\bmore like\b|"
    r"\brather than\b|\binstead of\b|\bnot really (?:a |an )?\w+,? (?:more|but|just)\b|\bi meant\b")
_DESCRIPTORS = re.compile(
    r"\b(?P<d>irritation|irritated|itch(?:ing|y|iness)?|burning|scratch(?:y|iness)|soreness|sore|"
    r"pain|painful|ache|aching|tightness|dryness|dry|rawness|discomfort|tickl(?:e|ing)|throbbing|"
    r"stabbing|sharp|dull|pressure|abrasion)\b")
_YES = re.compile(r"^(?:yes|yeah|yep|yup|ya|sure|correct|right|i do|i am|i have|it is|they are|"
                  r"a little|a bit|sometimes)\b")
_NO = re.compile(r"^(?:no|nope|nah|not really|none|nothing else|i don't|i do not|i'm not|"
                 r"not at all|neither|nothing)\b|\bjust (?:the |a |some )?\w+$")
_MEDICINE_QUESTION = re.compile(
    r"\b(?:what|which|any|recommend|suggest|give me|need)\b.{0,25}\b(?:medicines?|medications?|"
    r"meds|tablets?|pills?|drugs?|syrups?)\b|\b(?:medicines?|medications?|tablets?|pills?)\b.{0,20}"
    r"\b(?:should|can|could|do|did|to)\s+(?:i|it|we)\b|\bwhat (?:should|can|do) i take\b")
_SUMMARY = re.compile(r"\b(?:summary|summari[sz]e|recap|what (?:have|did) i (?:tell|told|say)|"
                      r"what do you know|list (?:my|the) symptoms|my symptoms so far)\b")
_SELF_PRESENT_HAD = re.compile(r"\b(?:also|too|as well|since|still|now|currently|right now|today)\b")
_PAST_ONLY = re.compile(r"\b(?:yesterday|last (?:night|week|month|year)|ago|before|earlier|used to|"
                        r"previously)\b")
_HAD = re.compile(r"\b(?:i|we)\s+had\b")


@dataclass
class Mention:
    key: str
    text: str
    status: str               # present | past | denied | possible


@dataclass
class Updates:
    mentions: list[Mention] = field(default_factory=list)
    onset: str | None = None
    onset_by_symptom: dict = field(default_factory=dict)
    onset_unknown: bool = False
    progression: str | None = None
    severity: str | None = None
    still: bool = False
    resolved: bool = False
    correction: bool = False
    descriptor: str | None = None
    yes: bool = False
    no: bool = False
    medicine_question: bool = False
    summary_request: bool = False

    @property
    def meaningful(self) -> bool:
        return bool(self.mentions or self.onset or self.onset_unknown or self.progression
                    or self.severity or self.still or self.resolved or self.correction
                    or self.yes or self.no or self.summary_request)


# ---------------------------------------------------------------- record helpers

def new_record() -> dict:
    return {"symptoms": {}, "asked": [], "pending": None, "advice": [], "turn": 0}


def ensure_record(value) -> dict:
    if not isinstance(value, dict) or not isinstance(value.get("symptoms"), dict):
        return new_record()
    for key, default in new_record().items():
        value.setdefault(key, default)
    return value


def active_symptoms(record: dict) -> list[str]:
    keys = [key for key, entry in record["symptoms"].items() if entry.get("status") in ("present", "possible")]
    return sorted(keys, key=lambda key: order_key(record, key))


def order_key(record: dict, key: str) -> tuple:
    """Order in which the patient reported symptoms. The session serializer sorts
    dict keys, so the order is kept explicitly in ``seq``."""
    entry = record["symptoms"][key]
    return (entry.get("added_turn", 0), entry.get("seq", 0))


def _next_seq(record: dict) -> int:
    return max((entry.get("seq", 0) for entry in record["symptoms"].values()), default=0) + 1


def is_active(record: dict) -> bool:
    return bool(active_symptoms(record)) or bool(record.get("pending"))


def label(record: dict, key: str) -> str:
    entry = record["symptoms"].get(key) or {}
    return entry.get("label") or _LEXICON.get(key, (key,))[0]


def focus_symptom(record: dict) -> str | None:
    """Most recently recorded or updated active symptom."""
    best = None
    for key, entry in record["symptoms"].items():
        if entry.get("status") not in ("present", "possible"):
            continue
        rank = (max(entry.get("added_turn", 0), entry.get("updated_turn", 0)), entry.get("seq", 0))
        if best is None or rank >= best[0]:
            best = (rank, key)
    return best[1] if best else None


# ---------------------------------------------------------------- parsing

def _clauses(text: str):
    start = 0
    for match in list(_CLAUSE_BREAK.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        yield start, text[start:end]
        start = match.end() if match else len(text)


def _mention_status(clause: str, start: int, had_is_present: bool) -> str:
    prefix = " ".join(re.findall(r"[a-z']+", clause[:start])[-6:])
    negations = list(_NEGATION.finditer(prefix))
    if negations and not re.search(r"\b(?:i|we)\s+(?:have|am|feel|got)\b",
                                   prefix[negations[-1].end():]):
        return "denied"
    if _UNCERTAINTY.search(prefix) or re.search(r"\b(?:think|guess|feel like) i (?:have|got|might|may)\b",
                                                prefix):
        return "possible"
    if _HAD.search(prefix) and not had_is_present:
        return "past"
    return "present"


def find_mentions(text: str, had_is_present: bool = False) -> list[Mention]:
    """Symptoms mentioned in `text`, one per key, with the user's wording."""
    found: dict[str, Mention] = {}
    first_seen: dict[str, int] = {}
    for offset, clause in _clauses(text):
        taken: list[tuple[int, int]] = []
        for key, patterns in _COMPILED.items():
            for pattern in patterns:
                match = pattern.search(clause)
                if not match:
                    continue
                span = match.span()
                if any(span[0] < end and start < span[1] for start, end in taken):
                    continue      # overlaps a longer/earlier match ("sore throat" vs "throat")
                taken.append(span)
                wording = match.group(0).strip()
                wording = re.sub(r"^(?:also|and)\s+", "", wording)
                status = _mention_status(clause, span[0], had_is_present)
                if key not in found or found[key].status != "present":
                    found[key] = Mention(key, wording, status)
                first_seen.setdefault(key, offset + span[0])
                break
    # In the order the patient said them, so the record and replies follow the patient.
    return sorted(found.values(), key=lambda mention: first_seen[mention.key])


def _onset_phrase(text: str) -> str | None:
    match = _ONSET.search(text)
    if not match:
        return None
    phrase = next(group for group in match.groups() if group)
    return re.sub(r"\s+", " ", phrase).strip()


def parse(text: str, record: dict, *, question: bool = False) -> Updates:
    """Extract symptom-record updates from one (typo-normalised) user message."""
    text = re.sub(r"\s+", " ", (text or "").lower()).strip()
    updates = Updates()
    pending = record.get("pending") or {}
    active = is_active(record)
    had_is_present = bool(_SELF_PRESENT_HAD.search(text)) or (active and not _PAST_ONLY.search(text))

    if not question or re.search(r"\b(?:i|i'm|i've|my|me)\b", text):
        updates.mentions = find_mentions(text, had_is_present=had_is_present)
    if _HAD.search(text) and _PAST_ONLY.search(text) and not _SELF_PRESENT_HAD.search(text):
        for mention in updates.mentions:
            if mention.status == "present":
                mention.status = "past"

    updates.onset = _onset_phrase(text)
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if updates.onset and len(sentences) > 1:
        # "fever since last night. i also have a headache." dates only the fever.
        for sentence in sentences:
            phrase = _onset_phrase(sentence)
            if phrase:
                for mention in find_mentions(sentence, had_is_present=had_is_present):
                    updates.onset_by_symptom.setdefault(mention.key, phrase)
    if pending.get("kind") == "onset" and _UNKNOWN_ONSET.search(text):
        updates.onset_unknown = True
    if _SAME.search(text):
        updates.progression = "same"
    elif _WORSE.search(text):
        updates.progression = "worse"
    elif _BETTER.search(text) and not re.search(r"\bfeel better\b.*\?", text):
        updates.progression = "better"
    severity = _SEVERITY.search(text)
    if severity and not any(m.key in ("chest pain", "trouble breathing") for m in updates.mentions):
        if severity.group("n"):
            updates.severity = f"{severity.group('n')}/10"
        else:
            updates.severity = next(name for name in ("mild", "moderate", "severe") if severity.group(name))
    updates.still = bool(_STILL.search(text))
    updates.resolved = bool(_RESOLVED.search(text)) and not updates.still
    updates.correction = bool(_CORRECTION.search(text))
    descriptor = _DESCRIPTORS.search(text)
    if descriptor and (updates.correction or pending.get("kind") == "warning"):
        updates.descriptor = descriptor.group("d")
    # A yes/no only counts as an answer in a short reply ("yes", "yeah a bit"), so
    # "I have a cough" is never read as "yes" to a safety question.
    short = len(re.findall(r"[a-z']+", text)) <= 4
    negated = bool(_NEGATION.search(text)) or any(m.status == "denied" for m in updates.mentions)
    updates.yes = (bool(_YES.search(text)) and not negated and not updates.mentions
                   and (short or bool(re.match(r"(?:yes|yeah|yep|yup)\b", text))))
    updates.no = (bool(_NO.search(text)) or (negated and short and not updates.mentions)) and not updates.yes
    updates.medicine_question = bool(_MEDICINE_QUESTION.search(text))
    updates.summary_request = bool(_SUMMARY.search(text))
    return updates


# ---------------------------------------------------------------- applying

def _targets(record: dict, updates: Updates) -> list[str]:
    """Which recorded symptoms a bare update ("getting worse") refers to."""
    named = [m.key for m in updates.mentions if m.status in ("present", "possible")
             and m.key in record["symptoms"]]
    if named:
        return named
    pending = record.get("pending") or {}
    pending_keys = [key for key in pending.get("symptoms") or [] if key in record["symptoms"]]
    if pending_keys:
        return pending_keys
    focus = focus_symptom(record)
    return [focus] if focus else []


def apply(record: dict, updates: Updates) -> list[dict]:
    """Apply `updates` to `record`; return the list of changes (for the reply)."""
    record["turn"] = record.get("turn", 0) + 1
    turn = record["turn"]
    symptoms = record["symptoms"]
    pending = record.get("pending") or {}
    kind = pending.get("kind")
    changes: list[dict] = []

    # 1) answers to the question we asked last turn
    if kind == "warning" and (updates.yes or updates.no):
        for key in pending.get("symptoms") or []:
            if key in symptoms:
                symptoms[key]["warning"] = "yes" if updates.yes else "no"
        changes.append({"type": "warning_yes" if updates.yes else "warning_no",
                        "symptoms": list(pending.get("symptoms") or []),
                        "question": pending.get("text")})
    elif kind == "other_symptoms" and updates.no and not updates.mentions:
        changes.append({"type": "no_other_symptoms"})
    elif kind == "offer_summary" and updates.yes:
        updates.summary_request = True
    elif kind == "past_check" and (updates.yes or updates.still or updates.no or updates.resolved):
        current = updates.yes or updates.still
        for key in pending.get("symptoms") or []:
            if key in symptoms:
                symptoms[key]["status"] = "present" if current else "resolved"
                symptoms[key]["updated_turn"] = turn
                changes.append({"type": "still" if current else "resolved", "symptom": key})
        updates.still = updates.resolved = False

    # 2) symptoms named in this message
    for mention in updates.mentions:
        entry = symptoms.get(mention.key)
        spec = _LEXICON[mention.key]
        if entry is None:
            symptoms[mention.key] = {
                "seq": _next_seq(record),
                "label": spec[0], "terms": [mention.text], "description": None,
                "status": mention.status, "onset": None, "progression": None, "severity": None,
                "self_described": spec[2], "warning": None, "added_turn": turn, "updated_turn": turn,
            }
            if mention.text not in (spec[0], mention.key) and spec[1] and mention.text != spec[1] \
                    and not re.fullmatch(rf"(?:my |the )?{re.escape(spec[1])}", mention.text):
                symptoms[mention.key]["description"] = mention.text
            changes.append({"type": {"present": "added", "possible": "possible", "past": "past",
                                     "denied": "denied"}[mention.status], "symptom": mention.key})
            continue
        entry["updated_turn"] = turn
        if mention.text not in entry["terms"]:
            entry["terms"].append(mention.text)
        if mention.status == entry["status"] or (mention.status == "present" and entry["status"] == "possible"
                                                  and not updates.correction):
            if mention.status == "present" and entry["status"] == "possible":
                entry["status"] = "present"
            changes.append({"type": "already_noted", "symptom": mention.key})
        else:
            entry["status"] = mention.status
            changes.append({"type": {"present": "now_present", "possible": "possible", "past": "past",
                                     "denied": "denied"}[mention.status], "symptom": mention.key})

    targets = _targets(record, updates)

    # 3) attributes that refer to the targeted symptoms
    if updates.onset and updates.onset_by_symptom:
        by_phrase: dict[str, list[str]] = {}
        for key, phrase in updates.onset_by_symptom.items():
            if key in symptoms:
                symptoms[key]["onset"] = phrase
                by_phrase.setdefault(phrase, []).append(key)
        for phrase, keys in by_phrase.items():
            changes.append({"type": "onset", "symptoms": keys, "onset": phrase})
    elif updates.onset:
        onset_targets = [m.key for m in updates.mentions if m.status in ("present", "past", "possible")]
        if not onset_targets and kind == "onset":
            onset_targets = [k for k in pending.get("symptoms") or [] if k in symptoms]
        if not onset_targets:
            onset_targets = [k for k in targets if not symptoms[k].get("onset")] or targets
        for key in onset_targets:
            symptoms[key]["onset"] = updates.onset
        if onset_targets:
            changes.append({"type": "onset", "symptoms": onset_targets, "onset": updates.onset})
    elif updates.onset_unknown:
        for key in pending.get("symptoms") or []:
            if key in symptoms:
                symptoms[key]["onset"] = "not sure"
        changes.append({"type": "onset_unknown"})

    if updates.progression:
        named = [m.key for m in updates.mentions if m.key in symptoms]
        if not named and kind != "progression":
            # "it's getting worse" with nothing named describes how the user is doing overall.
            targets = [k for k in active_symptoms(record) if symptoms[k]["status"] == "present"] or targets
        for key in targets:
            symptoms[key]["progression"] = updates.progression
            symptoms[key]["updated_turn"] = turn
        if targets:
            changes.append({"type": "progression", "symptoms": targets, "value": updates.progression})

    if updates.severity:
        for key in targets:
            symptoms[key]["severity"] = updates.severity
        if targets:
            changes.append({"type": "severity", "symptoms": targets, "value": updates.severity})

    if updates.still and kind != "past_check":
        for key in targets:
            if symptoms[key]["status"] in ("past", "possible", "resolved"):
                symptoms[key]["status"] = "present"
        if targets:
            changes.append({"type": "still", "symptom": targets[0], "symptoms": targets})

    if updates.resolved and kind != "past_check" and not updates.progression:
        resolved = [m.key for m in updates.mentions] or targets
        for key in resolved:
            if key in symptoms:
                symptoms[key]["status"] = "resolved"
                symptoms[key]["updated_turn"] = turn
        if resolved:
            changes.append({"type": "resolved", "symptoms": resolved})
            changes = [c for c in changes if not (c["type"] in ("already_noted", "added", "now_present")
                                                  and c.get("symptom") in resolved)]

    if updates.correction and updates.descriptor and targets and not any(
            c["type"] == "added" for c in changes):
        key = targets[0]
        entry = symptoms[key]
        area = _LEXICON[key][1]
        entry["description"] = f"{area} {updates.descriptor}" if area and area not in updates.descriptor \
            else updates.descriptor
        entry["terms"].append(entry["description"])
        changes.append({"type": "corrected", "symptom": key, "description": entry["description"]})
    elif kind == "warning" and updates.no and updates.descriptor:
        for key in pending.get("symptoms") or []:
            entry = symptoms.get(key)
            area = _LEXICON.get(key, (None, None))[1]
            if entry and area:
                entry["description"] = f"{area} {updates.descriptor}" if area not in updates.descriptor \
                    else updates.descriptor

    if updates.summary_request:
        changes.append({"type": "summary"})
    return changes


# ---------------------------------------------------------------- next question

def _question(record: dict, qid: str, kind: str, keys: list[str], text: str) -> dict:
    return {"id": qid, "kind": kind, "symptoms": keys, "text": text}


def _names(record: dict, keys: list[str]) -> str:
    names = [label(record, key) for key in keys]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def next_question(record: dict) -> dict | None:
    """One question that adds the most useful missing information, never repeated."""
    asked = set(record.get("asked") or [])
    symptoms = record["symptoms"]
    active = active_symptoms(record)
    past = [k for k, e in symptoms.items() if e.get("status") == "past"
            and f"past_check:{k}" not in asked]
    if past:
        key = past[-1]
        return _question(record, f"past_check:{key}", "past_check", [key],
                         f"Are you still experiencing the {label(record, key)} now, or has it gone away?")
    if not active:
        return None
    present = [k for k in active if symptoms[k]["status"] == "present"]
    if not present:
        if "other_symptoms" not in asked:
            names = _names(record, active)
            return _question(record, "other_symptoms", "other_symptoms", [],
                             f"What symptoms are you noticing that make you think of {names}?")
        return None

    newest_turn = max(symptoms[k]["added_turn"] for k in present)
    newest = [k for k in present if symptoms[k]["added_turn"] == newest_turn]

    # a) safety check, newest symptoms first, then any other current symptom.
    #    Symptoms that share one safety question are asked about together, once.
    asked_texts = _asked_warning_texts(record)
    older = [k for k in reversed(present) if k not in newest]
    for key in list(reversed(newest)) + older:
        if key in _WARNING_QUESTIONS and f"warning:{key}" not in asked and symptoms[key]["warning"] is None:
            text = _WARNING_QUESTIONS[key]
            if text in asked_texts:
                continue
            keys = [k for k in present if _WARNING_QUESTIONS.get(k) == text and symptoms[k]["warning"] is None]
            return _question(record, f"warning:{key}", "warning", keys, text)
    # b) onset of the newest symptoms
    missing = [k for k in newest if not symptoms[k].get("onset") and f"onset:{k}" not in asked]
    if missing:
        text = (f"When did your {label(record, missing[0])} start?" if len(missing) == 1
                else f"When did the {_names(record, missing)} start?")
        return _question(record, "onset:" + "+".join(missing), "onset", missing, text)
    # c) other symptoms (asked once)
    if "other_symptoms" not in asked:
        return _question(record, "other_symptoms", "other_symptoms", [],
                         "Have you noticed any other symptoms?")
    # d) onset for older symptoms
    for key in present:
        if not symptoms[key].get("onset") and f"onset:{key}" not in asked:
            return _question(record, f"onset:{key}", "onset", [key],
                             f"When did your {label(record, key)} start?")
    main = present[0]
    # e) progression of the main symptom
    if not symptoms[main].get("progression") and f"progression:{main}" not in asked:
        return _question(record, f"progression:{main}", "progression", [main],
                         f"{_is_are_cap(record, main)} your {label(record, main)} getting better, staying "
                         "the same, or getting worse?")
    # f) severity of the main symptom
    if not symptoms[main].get("severity") and f"severity:{main}" not in asked:
        return _question(record, f"severity:{main}", "severity", [main],
                         f"How would you describe your {label(record, main)} — mild, moderate or severe?")
    return None


def _is_are_cap(record: dict, key: str) -> str:
    return "Are" if label(record, key).endswith(("aches", "symptoms", "chills")) else "Is"


def _asked_warning_texts(record: dict) -> set[str]:
    asked = record.get("asked") or []
    return {_WARNING_QUESTIONS[qid.split(":", 1)[1]] for qid in asked
            if qid.startswith("warning:") and qid.split(":", 1)[1] in _WARNING_QUESTIONS}


def add_symptom(record: dict, key: str, status: str, wording: str | None = None) -> dict | None:
    """Record a symptom from a yes/no answer ("Do you have a cough?" -> "no").

    Returns the change, or None when the symptom is unknown or already has that status.
    """
    if key not in _LEXICON:
        return None
    spec = _LEXICON[key]
    turn = record.get("turn", 0)
    entry = record["symptoms"].get(key)
    if entry is None:
        record["symptoms"][key] = {
            "seq": _next_seq(record),
            "label": spec[0], "terms": [wording or spec[0]], "description": None,
            "status": status, "onset": None, "progression": None, "severity": None,
            "self_described": spec[2], "warning": None, "added_turn": turn, "updated_turn": turn,
        }
        return {"type": {"present": "added", "denied": "denied"}.get(status, status), "symptom": key}
    if entry["status"] == status:
        return None
    entry["status"] = status
    entry["updated_turn"] = turn
    return {"type": {"present": "now_present", "denied": "denied"}.get(status, status), "symptom": key}


def mark_asked(record: dict, question: dict | None) -> None:
    record["pending"] = question
    if question:
        asked = record.setdefault("asked", [])
        ids = [question["id"]]
        if question["kind"] == "onset":
            ids += [f"onset:{key}" for key in question["symptoms"]]
        for qid in ids:
            if qid not in asked:
                asked.append(qid)


# ---------------------------------------------------------------- summary

def describe(record: dict, key: str) -> str:
    entry = record["symptoms"][key]
    text = entry["label"]
    if entry.get("description") and entry["description"] != entry["label"]:
        text += f" (you described it as “{entry['description']}”)"
    details = []
    status = {"present": "current", "possible": "possible — you weren't sure", "past": "earlier",
              "resolved": "gone now", "denied": "you said you don't have this"}[entry["status"]]
    details.append(status)
    if entry.get("onset"):
        details.append(f"started {entry['onset']}" if entry["onset"] != "not sure" else "start time not sure")
    if entry.get("progression"):
        details.append({"worse": "getting worse", "better": "getting better",
                        "same": "staying the same"}[entry["progression"]])
    if entry.get("severity"):
        details.append(f"{entry['severity']}")
    if entry.get("self_described"):
        details.append("your own description, not a confirmed diagnosis")
    return f"{text}: " + ", ".join(details)


def summary_lines(record: dict) -> list[str]:
    order = sorted(record["symptoms"], key=lambda k: order_key(record, k))
    return [describe(record, key) for key in order]


def compact(record: dict) -> dict:
    """Small, model-friendly view of the record (for Groq context)."""
    return {
        key: {k: v for k, v in entry.items()
              if k in ("label", "description", "status", "onset", "progression", "severity",
                       "self_described") and v not in (None, False)}
        for key, entry in record["symptoms"].items()
    }
