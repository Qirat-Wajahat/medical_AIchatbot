"""Who wrote a reply: which Groq model, or the local templates and why.

Each chat message keeps a short code ("groq:openai/gpt-oss-120b", "limit", "local" ...) in the session.
A model is credited only for text that is really in the reply. An answer that was only used to
understand the message, or that failed the safety checks, is not credited as the writer.
"""

from __future__ import annotations

from flask import g, has_request_context

from app.ai import ai_reasoning, groq_responder
from app.ai.groq_responder import model_label

_WHY_LOCAL = {
    "limit": ("Local template · Groq limit reached",
              "The Groq models have reached their request limit, so this reply was written by the local templates."),
    "down": ("Local template · Groq did not answer",
             "Groq could not be reached or returned an error, so this reply was written by the local templates."),
    "off": ("Local template · Groq is off",
            "Groq is switched off or has no API key, so replies are written by the local templates."),
    "rejected": ("Local template · Groq answer not used",
                 "Groq answered, but its text was not used after the app's checks. The local templates wrote this."),
    "local": ("Local template", "Written by the app's own rules, without asking a Groq model."),
}


def _add(name: str, model: str | None) -> None:
    if model and has_request_context():
        models = g.setdefault(name, [])
        if model not in models:
            models.append(model)


def credit(result):
    """The text of this validated AI result is in the reply. Returns the result."""
    if isinstance(result, dict) and result.get("status") == "validated":
        _add("reply_writers", result.get("model"))
    return result


def credit_current() -> None:
    """The model that just answered on this thread wrote the reply."""
    _add("reply_writers", groq_responder.current_model())


def credit_reader(result) -> None:
    """This AI result helped to understand the message or pick a question, but its words are not shown."""
    if isinstance(result, dict) and result.get("status") == "validated":
        _add("reply_readers", result.get("model"))


def limit_reached() -> bool:
    """A Groq call of this request failed because of the request limit."""
    failed = [c for c in g.get("groq_calls", []) if not c["ok"]] if has_request_context() else []
    if any(c["outcome"] == "http_429_rate_limited" for c in failed):
        return True
    return bool(failed) and all(m["state"] == "limit" for m in groq_responder.model_states())


def take_writers() -> list[str]:
    """The models credited so far, cleared so that the next reply starts empty."""
    return g.pop("reply_writers", []) if has_request_context() else []


def code(photo: bool = False) -> str:
    """The source code for the reply that is about to be stored."""
    writers = take_writers()
    if writers:
        return ("photo:" if photo else "groq:") + ",".join(writers)
    calls = g.get("groq_calls", []) if has_request_context() else []
    if limit_reached():
        return "limit"
    if any(not c["ok"] for c in calls):
        return "down"
    readers = g.get("reply_readers", []) if has_request_context() else []
    if readers:
        return "read:" + ",".join(readers)
    if calls:
        return "rejected"
    return "local" if ai_reasoning.reasoning_available() else "off"


def with_card(source: str | None, writers: list[str]) -> str | None:
    """A consultation card is built by the rules; add the models whose text is inside it."""
    kind, _, models = (source or "").partition(":")
    if kind == "groq":
        writers = list(dict.fromkeys(models.split(",") + writers))
    return "card:" + ",".join(writers) if writers else source


def describe(source: str | None) -> dict | None:
    """{"kind", "label", "detail"} for the badge next to the bot's name."""
    if not source:
        return None
    kind, _, models = source.partition(":")
    if kind in _WHY_LOCAL:
        label, detail = _WHY_LOCAL[kind]
        return {"kind": "limit" if kind == "limit" else "local", "label": label, "detail": detail}
    ids = [m for m in models.split(",") if m]
    names = " + ".join(model_label(m) for m in ids)
    if kind == "photo":
        return {"kind": "groq", "label": f"Groq · {names} (photo)", "detail": f"Written by {names} from your photo."}
    if kind == "card":
        return {"kind": "groq", "label": f"Groq · {names} + local rules",
                "detail": f"The local rules built this summary; {names} wrote part of the text."}
    if kind == "read":
        return {"kind": "local", "label": f"Local template · message read by {names}",
                "detail": f"{names} helped to understand your message; the local templates wrote the reply."}
    backup = groq_responder.model_chain()[0] not in ids
    return {"kind": "groq", "label": f"Groq · {names}" + (" (backup)" if backup else ""),
            "detail": f"Written by the Groq model {names}."
                      + (" The first-choice model was not available." if backup else "")}


def _wait_text(seconds: int) -> str:
    if seconds < 90:
        return "in about a minute" if seconds > 45 else f"in about {seconds} seconds"
    if seconds < 5400:
        return f"in about {round(seconds / 60)} minutes"
    return f"in about {round(seconds / 3600)} hours"


def status() -> dict | None:
    """A notice for the page while a model is out of quota, or None when the first model is ready."""
    if not ai_reasoning.reasoning_available():
        return None
    states = groq_responder.model_states()
    ready = [m for m in states if m["state"] == "ready"]
    waiting = [m for m in states if m["state"] != "ready"]
    if not ready:
        seconds = min(m["seconds"] for m in waiting)
        reason = ("have reached their limit" if all(m["state"] == "limit" for m in waiting)
                  else "are at their limit or unavailable")
        which = f"All {len(states)} Groq models {reason}" if len(states) > 1 else "The Groq model has reached its limit"
        return {"state": "limit", "seconds": seconds,
                "text": f"{which}. The local templates are answering. Groq can be tried again {_wait_text(seconds)}."}
    if states[0]["state"] != "ready":
        first = states[0]
        reason = "has reached its Groq limit" if first["state"] == "limit" else "is not available on Groq"
        return {"state": "backup", "seconds": first["seconds"],
                "text": f"{first['label']} {reason}. {ready[0]['label']} is answering instead."}
    return None
