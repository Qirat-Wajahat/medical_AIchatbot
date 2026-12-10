"""HTML for the consultation summary, assessment and treatment plan.

Rendering only: every value comes from services/consultation.py. All patient
text is escaped. Cards contain no question marks, so a reply that carries a card
still asks at most one question.
"""

from __future__ import annotations

from html import escape

from services import patient_profile

_STATUS_BADGE = {
    "already_taken": ("Already taken", "badge-taken"),
    "avoid": ("Avoid", "badge-avoid"),
    "caution": ("Use with caution", "badge-caution"),
    "option": ("General option", "badge-option"),
}

DISCLAIMER = ("Anna Balla is an AI medical information assistant, not a licensed physician. This "
              "summary is general information, not a diagnosis or a prescription.")


def _q(text: str) -> str:
    return escape(str(text).replace("?", "."))


def _ul(items, cls: str = "") -> str:
    items = [item for item in items if item]
    if not items:
        return ""
    attr = f' class="{cls}"' if cls else ""
    return f"<ul{attr}>" + "".join(f"<li>{_q(item)}</li>" for item in items) + "</ul>"


def _facts(profile: dict, user_name: str | None) -> str:
    name = profile.get("name") or user_name
    rows = [
        ("Name", name or ("not given" if profile.get("name_declined") else "not yet known")),
        ("Age", profile.get("age_text") or "not yet known"),
    ]
    pregnancy = profile.get("pregnancy")
    if pregnancy in ("pregnant", "breastfeeding", "no"):
        rows.append(("Pregnancy / breastfeeding", {"pregnant": "pregnant", "breastfeeding": "breastfeeding",
                                                   "no": "no"}[pregnancy]))
    if profile.get("weight_kg"):
        rows.append(("Weight", f"{profile['weight_kg']:g} kg"))
    rows += [
        ("Allergies", patient_profile.describe_list(profile, "allergies", "no known allergies")),
        ("Long-term conditions", patient_profile.describe_list(profile, "conditions")),
        ("Regular medicines", patient_profile.describe_list(profile, "regular_medicines")),
        ("Taken for this illness", patient_profile.describe_list(profile, "illness_medicines", "nothing yet")),
    ]
    return ('<dl class="consult-facts">' + "".join(
        f"<dt>{_q(label)}</dt><dd>{_q(value)}</dd>" for label, value in rows) + "</dl>")


_RX_COLUMNS = (("medicine", "Medicine"), ("formulation", "Formulation"), ("strength", "Strength"),
               ("route", "Route"), ("dose", "Dose"), ("frequency", "Frequency"), ("duration", "Duration"))


def _rx_preview(rx: dict, rx_form: dict | None) -> str:
    """Preview of a prescription draft the patient may send for clinician review."""
    protocol = rx.get("protocol") or {}
    parts = ['<div class="consult-rx-draft">',
             '<p class="rx-pending-badge">PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION</p>',
             "<h6>Prescription draft from an approved protocol</h6>",
             f'<p class="consult-caveat">Protocol: {_q(protocol.get("title", ""))}, approved by a verified '
             "clinician. These lines are copied exactly from that protocol. A clinician "
             "must review your consultation and authorize the prescription before you use it.</p>",
             '<div class="consult-table-wrap"><table class="consult-table consult-rx"><thead><tr>']
    parts.append("".join(f"<th>{label}</th>" for _, label in _RX_COLUMNS) + "</tr></thead><tbody>")
    for item in rx.get("items") or []:
        parts.append("<tr>" + "".join(f"<td>{_q(item.get(key) or '')}</td>" for key, _ in _RX_COLUMNS) + "</tr>")
    parts.append("</tbody></table></div>")
    for excluded in rx.get("excluded") or []:
        reasons = " ".join(r["text"] for r in excluded["reasons"])
        parts.append(f'<p class="consult-note">Not included: {_q(excluded["medicine"])}. {_q(reasons)}</p>')
    if rx_form:
        parts.append(f'<form class="rx-request" method="post" action="{_q(rx_form["action"])}">'
                     f'<input type="hidden" name="csrf" value="{_q(rx_form["csrf"])}">'
                     '<button type="submit" class="rx-button">Send to a clinician for review</button>'
                     '<span class="rx-request-note">This saves your consultation summary so a clinician can '
                     "review it.</span></form>")
    parts.append("</div>")
    return "".join(parts)


def render(state: dict, assessment: dict, plan: dict, user_name: str | None = None,
           rx_form: dict | None = None) -> str:
    profile = state["profile"]
    parts = ['<div class="consult-card">',
             '<div class="consult-head"><span class="consult-kicker">Consultation summary</span>'
             f'<span class="consult-meta">{_q(DISCLAIMER)}</span></div>']
    if assessment.get("preliminary"):
        parts.append('<p class="consult-prelim">Preliminary: I still have a few questions, so this may '
                     'change as you tell me more.</p>')
    if assessment.get("see_doctor_today"):
        reasons = "; ".join(assessment["see_doctor_today"])
        parts.append(f'<div class="consult-alert"><strong>Please see a doctor today</strong>, because '
                     f'{_q(reasons)}.</div>')

    parts.append("<section><h5>About you</h5>" + _facts(profile, user_name) + "</section>")
    parts.append("<section><h5>Your symptoms</h5>" + _ul(assessment["symptom_lines"]) + "</section>")
    if assessment["findings"]:
        parts.append("<section><h5>Important findings</h5>" + _ul(assessment["findings"]) + "</section>")

    parts.append('<section class="consult-assessment"><h5>Possible explanations</h5>')
    if assessment["patterns"]:
        parts.append('<p class="consult-caveat">These are possibilities to discuss with a doctor, not a '
                     'diagnosis. Only an examination, and sometimes tests, can confirm the cause.</p><ul>')
        for pattern in assessment["patterns"]:
            parts.append(f"<li><strong>{_q(pattern['label'])}</strong>. {_q(pattern['explanation'])} "
                         f"<span class=\"consult-eval\">{_q(pattern['evaluation'])}</span></li>")
        parts.append("</ul>")
    else:
        parts.append("<p>Your symptoms don't match any pattern in my clinical rules, so I can't suggest "
                     "possible causes. A doctor needs to assess you in person.</p>")
    parts.append("</section>")

    parts.append('<section class="consult-warning"><h5>Get urgent medical care if you notice</h5>'
                 + _ul(assessment["warning_signs"]) + "</section>")

    parts.append('<section class="consult-plan"><h5>Treatment plan'
                 + (f": {_q(plan['protocol']['title'])}" if plan.get("protocol") else "") + "</h5>")
    if plan.get("minor"):
        parts.append('<p class="consult-alert">Because you are under 18, please share this with a parent '
                     'or guardian, and let them speak to a doctor or pharmacist before any medicine is '
                     'given.</p>')
    if plan["supportive_care"]:
        parts.append("<h6>Self-care</h6>" + _ul(plan["supportive_care"]))
    if plan["medicines"]:
        parts.append('<h6>Medicine information</h6><div class="consult-table-wrap"><table class="consult-table">'
                     "<thead><tr><th>Medicine</th><th>Purpose</th><th>Your safety check</th></tr></thead><tbody>")
        for med in plan["medicines"]:
            badge, cls = _STATUS_BADGE[med["status"]]
            notes = med["notes"] or ["No problems found in the information you've given."]
            parts.append(f"<tr><td>{_q(med['name'])}</td><td>{_q(med['purpose'])}</td>"
                         f"<td><span class=\"badge {cls}\">{_q(badge)}</span>{_ul(notes)}</td></tr>")
        parts.append("</tbody></table></div>")
    rx = plan.get("rx") or {}
    if rx.get("eligible"):
        parts.append(_rx_preview(rx, rx_form))
    elif plan["prescription_blocked"]:
        parts.append('<div class="consult-blocked"><strong>No individual prescription or dose</strong>'
                     + _ul(plan["prescription_blocked"]) + "</div>")
    if plan["not_recommended"]:
        parts.append("<h6>Not recommended</h6>" + _ul(plan["not_recommended"]))
    if plan["follow_up"]:
        parts.append("<h6>Follow-up</h6>" + _ul(plan["follow_up"]))
    parts.append("</section>")

    if assessment["unknown"]:
        parts.append("<section><h5>Still unknown</h5>" + _ul(assessment["unknown"]) + "</section>")

    sources = list(dict.fromkeys(
        part.strip() for source in [p["source"] for p in assessment["patterns"] if p.get("source")]
        + plan.get("sources", []) for part in source.split(";") if part.strip()))
    footer = "Sources: " + "; ".join(sources) + ". " if sources else ""
    footer += ("Clinical rules and medicine data are compiled from public references and are not yet "
               "reviewed by a clinician.")
    parts.append(f'<p class="consult-footer">{_q(footer)}</p></div>')
    return "".join(parts)
