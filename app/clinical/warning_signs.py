"""Warning-sign engine: separate clinical concepts, explicit states, clarification and correction.

Each warning sign is its own concept in ``data/clinical/clinical_rules.json``
(``warning_signs``), for example *difficulty swallowing* and *difficulty
breathing*. Pain when swallowing is NOT a warning sign; it is a "confusable"
feature that patients often describe when asked about difficulty swallowing.

State (``state["warnings"]``, plain JSON so it fits in the Flask session)::

    {concept_id: {"s": status, "t": turn, "src": source, "h": [earlier statuses], "c": 1 if corrected}}

    status   present      reported by the patient; active
             not_present  denied by the patient (ruled out)
             unclear      the answer was ambiguous; a clarification is pending
             resolved     was present, the patient now says it has gone
    source   answer | volunteered | clarified | corrected | screen

A synthetic concept ``any:<a>+<b>`` records a bare "yes" to a screening
question that names several emergency-level signs: an emergency is certain even
though the specific sign is not.

Rules
  * A bare "yes" is never assigned to a sign the patient may have confused with
    a benign feature ("Yes, it hurts when I swallow" -> unclear -> clarify).
  * An explicit statement about a sign ("I don't have difficulty breathing") is
    applied to that sign whatever question was asked.
  * A present sign is downgraded only by an explicit statement. An unclear reply
    never downgrades it; the safety advice stays and Anna asks to confirm.
  * Every change keeps the earlier status in ``h``; reports use the latest status.
"""

from __future__ import annotations

import re

from app.clinical import clinical_knowledge as ck
from app.conversation.symptom_analyzer import _NEGATION, _UNCERTAINTY, in_known_words

PRESENT, NOT_PRESENT, UNCLEAR, RESOLVED = "present", "not_present", "unclear", "resolved"
EMERGENCY, URGENT = "emergency", "urgent"

# "I have" / "I do" count as yes only on their own ("I have", "I do have that"): "I have a bad
# cough" in reply to "trouble breathing or chest pain?" reports a new symptom, not a yes.
_YES = re.compile(r"^(?:yes|yeah|yep|yup|ya|yah|sure|correct|right|a little|a bit|sometimes|kind of|"
                  r"kinda|sort of)\b"
                  r"|^(?:i do|i am|i have|i do have|it is|they are)"
                  r"(?: (?:it|that|them|those|both|one|some|too|yes|a little|a bit|sometimes))?[\s.!]*$")
_NO = re.compile(r"^(?:no|nope|nah|not really|none|nothing|i don't|i do not|i'm not|i am not|not at all|"
                 r"neither|never)\b")
_UNSURE = re.compile(r"\b(?:not sure|don't know|dont know|unsure|maybe|perhaps|i think so|possibly|"
                     r"can't tell|cannot tell|hard to say|i guess)\b")
_CORRECTION = re.compile(r"\b(?:actually|i meant|i mean|sorry|misunderstood|mistake|wrong|didn't mean|"
                         r"did not mean|correction|to be clear|not what i meant)\b")
_GONE = re.compile(r"\b(?:gone(?: now| away)?|went away|stopped|resolved|settled|better now|no longer|"
                   r"not anymore|anymore|eased)\b")
_CLAUSE = re.compile(r"[.!?;]|\b(?:but|however|although)\b")


# ---------------------------------------------------------------- registry

def registry() -> dict:
    return ck.rules().get("warning_signs") or {}


def concept(cid: str) -> dict:
    if cid.startswith("any:"):
        members = cid[4:].split("+")
        specs = [registry().get(m) or {} for m in members]
        return {"label": "one of: " + ", ".join(s.get("short", m) for s, m in zip(specs, members)),
                "short": " or ".join(s.get("short", m) for s, m in zip(specs, members)),
                "urgency": EMERGENCY if any(s.get("urgency") == EMERGENCY for s in specs) else URGENT,
                "advice": next((s["advice"] for s in specs if s.get("advice")), ""),
                "members": members}
    return registry().get(cid) or {}


def urgency(cid: str) -> str:
    return concept(cid).get("urgency", URGENT)


def _compiled(cid: str, key: str) -> list[re.Pattern]:
    cache = ck._CACHE.setdefault("warning_regex", {})
    token = (cid, key)
    if token not in cache:
        cache[token] = [re.compile(p) for p in (concept(cid).get(key) or [])]
    return cache[token]


def _confusable_regex(feature: str) -> list[re.Pattern]:
    cache = ck._CACHE.setdefault("confusable_regex", {})
    if feature not in cache:
        spec = (ck.rules().get("confusable_features") or {}).get(feature) or {}
        cache[feature] = [re.compile(p) for p in spec.get("patterns") or []]
    return cache[feature]


def confusable_label(feature: str) -> str:
    return ((ck.rules().get("confusable_features") or {}).get(feature) or {}).get("label", feature)


# ---------------------------------------------------------------- text analysis

def _clauses(text: str):
    start = 0
    for match in list(_CLAUSE.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        yield text[start:end]
        start = match.end() if match else len(text)


def _status_in_clause(clause: str, start: int) -> str:
    prefix = " ".join(re.findall(r"[a-z']+", clause[:start]))
    negations = list(_NEGATION.finditer(prefix))
    if negations and not re.search(r"\b(?:i|we)\s+(?:have|am|feel|got)\b", prefix[negations[-1].end():]):
        return "absent"
    if _UNCERTAINTY.search(prefix) or _UNSURE.search(prefix):
        return "uncertain"
    return "present"


def detect(text: str) -> dict:
    """Explicit statements about warning signs in ``text``.

    Returns {concept_id: {"status": present|absent|uncertain, "strength": strong|soft}}.
    """
    text = in_known_words(re.sub(r"\s+", " ", (text or "").lower().replace("’", "'")))
    found: dict = {}
    for clause in _clauses(text):
        for cid in registry():
            for strength in ("strong", "soft"):
                for pattern in _compiled(cid, strength):
                    match = pattern.search(clause)
                    if not match:
                        continue
                    status = _status_in_clause(clause, match.start())
                    if status == "present" and _GONE.search(clause[match.end():]):
                        status = "gone"
                    previous = found.get(cid)
                    # Strong evidence wins; a present mention wins over an absent one in another clause
                    # only when it is at least as strong.
                    if previous is None or (strength == "strong" and previous["strength"] == "soft") \
                            or (previous["status"] == "absent" and status == "present"
                                and previous["strength"] == strength):
                        found[cid] = {"status": status, "strength": strength}
                    break
                if cid in found and found[cid]["strength"] == strength:
                    break
    return found


def confusables(text: str) -> set[str]:
    """Benign features described in ``text`` that can be mistaken for a warning sign."""
    lowered = re.sub(r"\s+", " ", (text or "").lower().replace("’", "'"))
    hits = set()
    for feature in ck.rules().get("confusable_features") or {}:
        if any(p.search(lowered) for p in _confusable_regex(feature)):
            hits.add(feature)
    return hits


# A bare acknowledgement ("ok", "hmm") answers neither yes nor no to a safety question.
_ACK_ONLY = re.compile(r"^(?:ok(?:ay)?|k|hmm+|um+|alright|all right|right|fine|i see|got it)[\s.!]*$")


def polarity(text: str) -> str | None:
    lowered = re.sub(r"\s+", " ", (text or "").lower().replace("’", "'")).strip()
    # "I'm not sure" starts like "I'm not", but it is not a "no".
    if _UNSURE.search(lowered):
        return "unclear"
    if _NO.match(lowered):
        return "no"
    if _YES.match(lowered):
        return "yes"
    return None


# ---------------------------------------------------------------- state

def table(state: dict) -> dict:
    value = state.get("warnings")
    if not isinstance(value, dict):
        value = {}
        state["warnings"] = value
    return value


def status(state: dict, cid: str) -> str | None:
    entry = table(state).get(cid)
    return entry.get("s") if entry else None


def _set(state: dict, cid: str, new: str, turn: int, source: str, corrected: bool = False) -> dict | None:
    entries = table(state)
    entry = entries.get(cid)
    if entry and entry.get("s") == new:
        return None
    before = entry.get("s") if entry else None
    history = (entry.get("h") if entry else []) or []
    if before:
        history = (history + [before])[-4:]
    entries[cid] = {"s": new, "t": turn, "src": source, "h": history}
    if corrected or (entry and entry.get("c")):
        entries[cid]["c"] = 1
    if entry and entry.get("q"):
        entries[cid]["q"] = entry["q"]
    return {"concept": cid, "before": before, "after": new, "source": source, "corrected": corrected}


def mark_clarification_asked(state: dict, cid: str) -> None:
    entry = table(state).get(cid)
    if entry is not None:
        entry["q"] = entry.get("q", 0) + 1


def clarification_count(state: dict, cid: str) -> int:
    return (table(state).get(cid) or {}).get("q", 0)


def _resolve_screens(state: dict, turn: int, changes: list) -> None:
    """Drop a synthetic "any:" sign once each member is known individually."""
    for cid, entry in list(table(state).items()):
        if not cid.startswith("any:") or entry.get("s") != PRESENT:
            continue
        members = cid[4:].split("+")
        statuses = [status(state, m) for m in members]
        if any(s == PRESENT for s in statuses):
            change = _set(state, cid, NOT_PRESENT, turn, "clarified")
            if change:
                change["superseded"] = True
                changes.append(change)
        elif all(s == NOT_PRESENT for s in statuses):
            change = _set(state, cid, NOT_PRESENT, turn, "corrected", corrected=True)
            if change:
                changes.append(change)


def context_ok(cid: str, present) -> bool:
    """Whether a sign means something with the patient's symptoms. Some signs only matter in
    context: shivering or back pain is a kidney-infection warning only with urinary symptoms.
    ``present`` None means the caller has no symptom context (no filtering)."""
    required = concept(cid).get("requires_any_symptom") if not cid.startswith("any:") else None
    return present is None or not required or bool(set(required) & set(present))


def apply(state: dict, text: str, pending: dict | None, turn: int, present=None) -> dict:
    """Update warning signs from one patient message.

    Returns {"changes": [...], "new_present": [cid], "clarify": [cid], "confirm": [cid],
             "corrected": [change], "resolved": [change]}.
    """
    pending = pending or {}
    asked = list(pending.get("concepts") or []) if pending.get("kind") in ("warning", "warning_followup") else []
    lowered = re.sub(r"\s+", " ", (text or "").lower().replace("’", "'")).strip()
    mentions = {cid: m for cid, m in detect(lowered).items() if cid in asked or context_ok(cid, present)}
    benign = confusables(lowered)
    answer = polarity(lowered)
    correction_cue = bool(_CORRECTION.search(lowered))
    out = {"changes": [], "new_present": [], "clarify": [], "confirm": [], "corrected": [], "resolved": [],
           "still_unclear": []}

    def record(change):
        if not change:
            return
        out["changes"].append(change)
        if change["after"] == PRESENT:
            out["new_present"].append(change["concept"])
        if change["after"] == UNCLEAR:
            out["clarify"].append(change["concept"])
        if change.get("corrected"):
            out["corrected"].append(change)
        if change["after"] == RESOLVED:
            out["resolved"].append(change)

    def confusable_for(cid: str) -> bool:
        return bool(set(concept(cid).get("confusable") or []) & benign)

    # 1) explicit statements, whatever was asked
    for cid, mention in mentions.items():
        before = status(state, cid)
        kind = mention["status"]
        if kind == "present":
            if mention["strength"] == "soft" and confusable_for(cid):
                if before != PRESENT:
                    record(_set(state, cid, UNCLEAR, turn, "answer"))
                continue
            record(_set(state, cid, PRESENT, turn, "answer" if cid in asked else "volunteered"))
        elif kind == "absent":
            if before == PRESENT:
                corrected = correction_cue or cid in asked
                record(_set(state, cid, NOT_PRESENT if corrected else RESOLVED, turn,
                            "corrected" if corrected else "volunteered", corrected=corrected))
            else:
                record(_set(state, cid, NOT_PRESENT, turn,
                            "clarified" if before == UNCLEAR else ("answer" if cid in asked else "volunteered")))
        elif kind == "gone":
            if before == PRESENT:
                record(_set(state, cid, RESOLVED, turn, "volunteered"))
        elif kind == "uncertain" and before != PRESENT:
            record(_set(state, cid, UNCLEAR, turn, "answer"))

    # 2) the yes / no / unclear answer to the warning question we asked
    remaining = [cid for cid in asked if cid not in mentions]
    named = [cid for cid in asked if (mentions.get(cid) or {}).get("status") == "present"]
    if named and answer == "yes":
        # "Yes, my gums have been bleeding": the yes is about the sign they named. The other
        # signs in the screen stay unanswered (asked again), never assumed present or absent.
        remaining = []
    if remaining and pending.get("kind") == "warning":
        screen = len(remaining) > 1 and len(asked) > 1
        for cid in remaining:
            before = status(state, cid)
            if answer == "no":
                if before == PRESENT:
                    # A bare "no" does not withdraw an emergency sign; ask to confirm.
                    out["confirm"].append(cid)
                else:
                    record(_set(state, cid, NOT_PRESENT, turn, "clarified" if before == UNCLEAR else "answer"))
            elif answer == "yes":
                if confusable_for(cid):
                    record(_set(state, cid, UNCLEAR, turn, "answer"))
                elif not screen:
                    record(_set(state, cid, PRESENT, turn, "answer"))
            elif (answer == "unclear" or _ACK_ONLY.match(lowered)
                  or (answer is None and benign and any(confusable_for(c) for c in remaining))):
                if before == UNCLEAR:
                    out["still_unclear"].append(cid)     # asked again, still not clear
                elif before != PRESENT:
                    record(_set(state, cid, UNCLEAR, turn, "answer"))
                else:
                    out["confirm"].append(cid)
        if screen and answer == "yes" and not any(confusable_for(c) for c in remaining):
            # "Yes" to a screen of emergency-level signs: an emergency, even if we don't know which sign.
            record(_set(state, "any:" + "+".join(remaining), PRESENT, turn, "screen"))
        elif screen and answer == "yes":
            for cid in remaining:
                if status(state, cid) != UNCLEAR:
                    record(_set(state, cid, UNCLEAR, turn, "answer"))

    # 3) a reply after urgent advice: only an explicit, clear correction withdraws the sign
    if pending.get("kind") == "warning_followup":
        for cid in asked:
            if cid in mentions or status(state, cid) != PRESENT:
                continue
            members = cid[4:].split("+") if cid.startswith("any:") else [cid]
            explained_by_benign = any(set(concept(m).get("confusable") or []) & benign for m in members)
            if answer == "no" and (correction_cue or explained_by_benign):
                record(_set(state, cid, NOT_PRESENT, turn, "corrected", corrected=True))
            elif answer == "no" or answer == "unclear" or correction_cue:
                out["confirm"].append(cid)

    _resolve_screens(state, turn, out["changes"])
    out["clarify"] = [c for c in dict.fromkeys(out["clarify"]) if status(state, c) == UNCLEAR]
    # Only a sign that is still recorded as present needs confirming.
    out["confirm"] = [c for c in dict.fromkeys(out["confirm"]) if status(state, c) == PRESENT]
    return out


# ---------------------------------------------------------------- views

def active(state: dict) -> list[str]:
    return [cid for cid, e in table(state).items() if e.get("s") == PRESENT]


def active_emergency(state: dict) -> list[str]:
    return [cid for cid in active(state) if urgency(cid) == EMERGENCY]


def unclear(state: dict) -> list[str]:
    return [cid for cid, e in table(state).items() if e.get("s") == UNCLEAR]


def ruled_out(state: dict) -> list[str]:
    return [cid for cid, e in table(state).items() if e.get("s") == NOT_PRESENT and not cid.startswith("any:")]


def resolved(state: dict) -> list[str]:
    return [cid for cid, e in table(state).items() if e.get("s") == RESOLVED]


def corrected(state: dict) -> list[str]:
    return [cid for cid, e in table(state).items() if e.get("c")]


def label(cid: str) -> str:
    return concept(cid).get("label", cid)


def short(cid: str) -> str:
    return concept(cid).get("short", cid)


def advice(cids: list[str]) -> str:
    """Urgent advice for newly reported signs, most urgent first."""
    ordered = sorted(cids, key=lambda c: 0 if urgency(c) == EMERGENCY else 1)
    texts = list(dict.fromkeys(concept(c).get("advice", "") for c in ordered if concept(c).get("advice")))
    return " ".join(texts)


def question_for(cids: list[str]) -> str:
    if len(cids) == 1:
        return concept(cids[0]).get("question") or f"Do you have {short(cids[0])}?"
    names = [short(c) for c in cids]
    if len(names) == 2 and not any(" or " in n or n.startswith("being ") for n in names):
        return f"Do you have either {names[0]} or {names[1]}?"
    if len(names) == 2:
        return f"Do you have either of these: {names[0]}, or {names[1]}?"
    return "Do you have any of these: " + ", ".join(names[:-1]) + ", or " + names[-1] + "?"


def clarify_text(cid: str) -> str:
    spec = concept(cid)
    return spec.get("clarify") or f"Just to be sure, do you have {spec.get('short', cid)} right now?"


def confirm_text(cid: str) -> str:
    return (f"Just to be sure, because this matters for your safety: do you have "
            f"{short(cid)} right now?")


def summary(state: dict) -> dict:
    """Latest warning-sign state for reports (never the outdated earlier answer)."""
    entries = table(state)

    def describe(cid):
        entry = entries[cid]
        text = label(cid)
        if entry.get("c"):
            previous = [h for h in entry.get("h") or [] if h != entry["s"]]
            if previous:
                text += f" (corrected by you; earlier recorded as {previous[-1].replace('_', ' ')})"
        elif entry.get("src") == "clarified":
            text += " (confirmed after clarification)"
        return text

    return {
        "active": [describe(c) for c in active(state)],
        "ruled_out": [describe(c) for c in ruled_out(state)],
        "resolved": [describe(c) for c in resolved(state)],
        "unclear": [describe(c) for c in unclear(state)],
    }
