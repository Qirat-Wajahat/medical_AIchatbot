"""HTML for the consultation summary, assessment and treatment plan.

Rendering only: every value comes from app/clinical/consultation.py. All patient
text is escaped. Cards contain no question marks, so a reply that carries a card
still asks at most one question.
"""

from __future__ import annotations

import re
from html import escape
from urllib.parse import urlencode, urlparse

from app.clinical import pack_dose
from app.conversation import patient_profile

_STATUS_BADGE = {
    "already_taken": ("Already taken", "badge-taken"),
    "avoid": ("Avoid", "badge-avoid"),
    "caution": ("Use with caution", "badge-caution"),
    "option": ("Suggested option", "badge-option"),
    "everyday": ("No prescription needed", "badge-option"),
    "prescription": ("Prescription only", "badge-rx"),
    "unverified": ("Ask a pharmacist first", "badge-check"),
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
    """Only what the patient told us, with unknown kept distinct from "none"."""
    name = profile.get("name") or user_name
    rows = []
    if name:
        rows.append(("Name", name))
    rows.append(("Age", profile.get("age_text") or ("not given" if patient_profile.declined(profile, "age")
                                                    else "not asked (not needed for this advice)")))
    if profile.get("sex"):
        rows.append(("Sex (as you told me)", profile["sex"]))
    pregnancy = {"pregnant": "pregnant", "no": "not pregnant", "not_possible": "not possible",
                 "not_sure": "unknown (you were not sure, so treated as possible)"}.get(profile.get("pregnancy"))
    if pregnancy:
        rows.append(("Pregnancy", pregnancy))
    if profile.get("breastfeeding") in ("yes", "no"):
        rows.append(("Breastfeeding", "yes" if profile["breastfeeding"] == "yes" else "no"))
    if profile.get("weight_kg"):
        rows.append(("Weight", f"{profile['weight_kg']:g} kg"))

    def listed(field, empty):
        value = profile[field]
        if value["status"] == patient_profile.UNKNOWN and not value["items"]:
            return "not known"
        return patient_profile.describe_list(profile, field, empty)

    rows += [
        ("Allergies", listed("allergies", "no known allergies")),
        ("Taken for this illness", listed("illness_medicines", "nothing yet")),
        ("Long-term conditions", listed("conditions", "none reported")),
        ("Regular medicines", listed("regular_medicines", "none reported")),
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


def _sources(assessment: dict, plan: dict) -> list[str]:
    seen, out = set(), []
    for source in [p["source"] for p in assessment["patterns"] if p.get("source")] + plan.get("sources", []):
        for part in source.split(";"):
            part = part.strip()
            base = part.split("(")[0].strip().lower()
            if part and base not in seen:
                seen.add(base)
                out.append(part)
    return out


def _explanations(assessment: dict) -> str:
    parts = ['<section class="consult-assessment"><h5>Possible explanations</h5>']
    ai = assessment.get("ai_assessment") or {}
    ai_reviews = ({e["pattern_id"]: e for e in ai.get("explanations") or []}
                  if ai.get("status") == "validated" else {})
    if assessment["patterns"]:
        parts.append('<p class="consult-caveat">These are possibilities to discuss with a doctor, not a '
                     'diagnosis. They come from matching your answers against my clinical rules; only an '
                     'examination, and sometimes tests, can confirm the cause.</p><ul class="consult-explanations">')
        for pattern in assessment["patterns"]:
            item = [f"<strong>{_q(pattern['label'])}</strong>. {_q(pattern['explanation'])}"]
            if pattern.get("why"):
                item.append(f'<div class="consult-why"><em>What fits:</em> {_q("; ".join(pattern["why"]))}.</div>')
            if pattern.get("against"):
                item.append(f'<div class="consult-why"><em>What does not fit:</em> '
                            f'{_q("; ".join(pattern["against"]))}.</div>')
            unknown = list(pattern.get("unknown") or []) + list(pattern.get("needs_examination") or [])
            if unknown:
                item.append(f'<div class="consult-why"><em>Not yet known:</em> {_q("; ".join(unknown))}.</div>')
            item.append(f'<span class="consult-eval">{_q(pattern["evaluation"])}</span>')
            review = ai_reviews.get(pattern["id"])
            if review:
                item.append(f'<div class="consult-ai-review"><em>AI evidence review ({_q(review["fit"])} fit):</em> '
                            f'{_q(review["plain_summary"] or "")}'
                            + (f' Missing: {_q("; ".join(review["missing_information"]))}.'
                               if review.get("missing_information") else "") + "</div>")
            parts.append("<li>" + " ".join(item) + "</li>")
        parts.append("</ul>")
    uncovered = assessment.get("ai_uncovered") or {}
    ai_written = uncovered.get("status") == "validated"
    for limitation in assessment.get("limitations") or []:
        if ai_written and limitation.startswith("My clinical knowledge base has no reliable pattern"):
            limitation = ("My reviewed clinical rules have no pattern for " + ", ".join(uncovered["symptoms"])
                          + ", so the possibilities below were written by the AI model (Groq). They are "
                          "common causes to discuss with a doctor, not a diagnosis.")
        elif (limitation.startswith("My clinical knowledge base has no reliable pattern")
              and (assessment.get("model_matches") or {}).get("names")):
            limitation = "My reviewed clinical rules have no pattern for these symptoms, so a doctor should assess you."
        parts.append(f'<p class="consult-caveat">{_q(limitation)}</p>')
    if ai_written:
        parts.append('<ul class="consult-explanations consult-ai-written">')
        for cause in uncovered["possible_causes"]:
            why = f" {_q(cause['why'])}" if cause.get("why") else ""
            parts.append(f"<li><strong>{_q(cause['name'])}</strong>.{why}</li>")
        parts.append("</ul>")
        for title, key in (("What may help", "self_care"), ("See a doctor if", "see_doctor_if")):
            if uncovered.get(key):
                parts.append(f'<p><em>{title}:</em></p><ul>'
                             + "".join(f"<li>{_q(item)}</li>" for item in uncovered[key]) + "</ul>")
    parts.append(_model_matches(assessment))
    parts.append("</section>")
    return "".join(parts)


def _model_matches(assessment: dict) -> str:
    """Conditions the project's trained models matched, beyond the reviewed rules."""
    matches = assessment.get("model_matches") or {}
    shown = " ".join(p["label"].lower() for p in assessment.get("patterns") or [])
    names = [n for n in matches.get("names") or [] if n.lower() not in shown]
    out = ""
    if names:
        out = ('<p class="consult-model-matches"><em>Also worth asking a doctor about:</em> ' + _q(", ".join(names))
               + ". Your answers resemble these conditions in open symptom datasets. That is a statistical match "
                 "from a model not tested on real patients, not a diagnosis.</p>")
    if matches.get("needs_examination"):
        out += ('<p class="consult-model-matches">Less common causes can also look like this and need an '
                "examination or tests, so see a doctor if it does not settle.</p>")
    return out


_ACTION_TEXT = {
    "self_care": "self-care at home should be enough for now",
    "pharmacist": "self-care, and a pharmacist can help you choose a medicine",
    "see_doctor_soon": "please arrange to see a doctor",
    "see_doctor_today": "please see a doctor today",
    "emergency": "you need urgent medical care",
}


def _in_short(assessment: dict, plan: dict) -> str:
    """Two or three sentences at the top. Uses the validated AI summary when there is one; the
    recommended next step always comes from the rules (the AI can only make it more cautious)."""
    if assessment.get("emergency"):
        return ""
    action = assessment.get("deterministic_next_action") or "self_care"
    ai = assessment.get("ai_assessment") or {}
    levels = list(_ACTION_TEXT)
    if (ai.get("status") == "validated" and ai.get("recommended_next_action") in levels
            and levels.index(ai["recommended_next_action"]) > levels.index(action)
            and ai["recommended_next_action"] != "emergency"):
        action = ai["recommended_next_action"]
    text = ""
    if ai.get("status") == "validated" and ai.get("summary"):
        text = ai["summary"].rstrip(".") + ". "
    elif assessment.get("patterns"):
        label = assessment["patterns"][0]["label"].split(",")[0].rstrip(". ")
        label = re.sub(r"^(A|An|The) ", lambda m: m.group(1).lower() + " ", label)
        text = "This most often fits " + label + ", but that is not a diagnosis. "
    text += "Next step: " + _ACTION_TEXT[action] + "."
    return f'<p class="consult-in-short"><strong>In short:</strong> {_q(text)}</p>'


def _reasoning_note(assessment: dict) -> str:
    ai = assessment.get("ai_assessment") or {}
    status = ai.get("status")
    if (assessment.get("ai_uncovered") or {}).get("status") == "validated":
        return ("The possible causes, self-care and warning signs above were written by the Groq model, "
                "because my reviewed rules do not cover these symptoms, and passed a safety check (no doses, "
                "medicines, brands or diagnoses). The next step and urgency still come from the clinical rules.")
    if status == "validated":
        return ("The evidence review and summary were produced by the Groq model and checked against your "
                "answers and the retrieved clinical rules.")
    if status == "invalid":
        return "The Groq model's evidence review failed validation and was not used; this summary is rules-only."
    if ai.get("groq_outcome") in (None, "disabled", "not_called"):
        return "This summary was produced by the clinical rules only."
    return "The Groq model was unavailable, so this summary was produced by the clinical rules only."


def _warning_check(assessment: dict) -> str:
    view = assessment.get("warning_state") or {}
    rows = []
    if view.get("active"):
        rows.append(("Reported warning signs (please get urgent care)", view["active"]))
    if view.get("unclear"):
        rows.append(("Could not be confirmed or ruled out", view["unclear"]))
    if view.get("ruled_out"):
        rows.append(("Checked and not present", view["ruled_out"]))
    if view.get("resolved"):
        rows.append(("Reported earlier, now gone", view["resolved"]))
    corrections = assessment.get("corrections") or []
    if not rows and not corrections:
        return ""
    parts = ["<section><h5>Warning-sign check</h5>"]
    for title, items in rows:
        parts.append(f"<h6>{_q(title)}</h6>" + _ul(items))
    if corrections:
        parts.append("<h6>Corrected by you (the latest answer is used)</h6>" + _ul(corrections))
    parts.append("</section>")
    return "".join(parts)


_CHECK_FIRST = {
    "option": "Ask a pharmacist to confirm it suits you before buying.",
    "caution": "Ask a pharmacist or doctor before using it (see the safety note).",
    "already_taken": "You have already taken this; do not take a second product with the same ingredient.",
    "avoid": "Do not take this for now.",
    "prescription": "Only a doctor can prescribe this. Show this summary to a doctor, who decides whether you need it.",
    "unverified": "Ask a pharmacist to confirm it suits you (allergies, age, pregnancy, other medicines) before buying.",
}


def _https(url) -> str | None:
    parsed = urlparse(str(url or "").strip())
    return parsed.geturl() if parsed.scheme == "https" and parsed.netloc else None


def _pack_origin(example: dict) -> str:
    """Where the pack in the photo is sold. A US pack is only for recognising the medicine."""
    if example.get("country") == "United States":
        return "Photo of a pack sold in the United States (DailyMed). Packs in Pakistan look different."
    return "Example product sold in Pakistan."


def _picture_search(name: str) -> str:
    """A web image search for a medicine without a verified photo. Only the medicine name is in the link."""
    url = "https://www.google.com/search?" + urlencode({"tbm": "isch", "q": f"{name} medicine pack"})
    return (f'<a class="consult-med-search" href="{escape(url, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">Search the web for a picture</a>')


def render_medicine_photos(medicines: list[dict]) -> str:
    """Pack photos the patient asked to see. ``medicines`` come from consultation.add_ai_medicines, so the
    allergy, age and pregnancy checks have already set each status."""
    shown = [m for m in medicines if (m.get("example") or {}).get("image_path")]
    parts = []
    if shown:
        parts.append("<p>Here is what the pack looks like:</p>" if len(shown) == 1 else
                     "<p>Here is what the packs look like:</p>")
        parts.append('<div class="consult-medicine-grid" role="list">')
        for med in shown:
            badge, cls = _STATUS_BADGE[med["status"]]
            parts.append('<article class="consult-medicine-card" role="listitem">' + _medicine_image(med)
                         + '<div class="consult-medicine-body"><div class="consult-medicine-heading"><div>'
                         + f'<h6>{_q(med["example"]["product_name"])}</h6>'
                         + f'<p class="consult-med-generic">{_q(med["name"])}</p></div>'
                         + f'<span class="badge {cls}">{_q(badge)}</span></div>'
                         + "".join(f'<p class="consult-med-line">{_q(note)}</p>' for note in med.get("notes") or [])
                         + f'<p class="consult-med-example">{_q(_pack_origin(med["example"]))}</p></div></article>')
        parts.append("</div><p class=\"consult-caveat\">A picture does not mean the medicine is right for you: ask a pharmacist first.</p>")
    for med in medicines:
        if med not in shown:
            parts.append(f'<p>I have no verified photo of {_q(med["name"])}. {_picture_search(med["name"])}, or ask a '
                         "pharmacist to show you the pack.</p>")
    return "".join(parts)


def render_everyday_care(entries: list[dict], cards: list[dict], left_out: list[str], long_lasting: bool = False) -> str:
    """The direct answer to a minor complaint: what it usually is, products with photos, self-care, when to see a
    doctor. No question is asked."""
    parts = [f'<p>{_q(" ".join(entry["say"] for entry in entries))}</p>']
    if long_lasting:
        parts += [f'<p class="consult-note">{_q(entry["long"])}</p>' for entry in entries if entry.get("long")]
    lead = next((entry["lead"] for entry in entries if entry.get("lead")), None)
    if lead and len(cards) > 1:
        parts.append(f"<p>{_q(lead)}</p>")
    parts.append(render_everyday_products(cards))
    if left_out:
        parts.append("<h6>Left out for you</h6>" + _ul(left_out))
    parts.append("<h6>What else helps</h6>" + _ul([tip for entry in entries for tip in entry["self_care"]]))
    parts.append("<h6>See a doctor if</h6>" + _ul([sign for entry in entries for sign in entry["see_doctor"]]))
    parts.append('<p class="consult-caveat">General information for adults, not a prescription. Not yet reviewed by a '
                 "clinician.</p>")
    return "".join(parts)


def render_everyday_products(cards: list[dict]) -> str:
    if not cards:
        return ""
    parts = ['<div class="consult-medicine-grid" role="list">']
    for card in cards:
        badge, cls = _STATUS_BADGE[card["status"]]
        lines = [f"<strong>Note:</strong> {_q(note)}" for note in card["notes"]]
        lines += [_q(card["use"]), _pack_dose_html(card.get("pack_dose"))]
        ask = " or ".join(x for x in (card["ask_first"], "you are pregnant" if card["pregnancy"] else None) if x)
        if ask:
            lines.append(f"<strong>Ask a pharmacist first only if</strong> {_q(ask)}.")
        parts.append('<article class="consult-medicine-card" role="listitem">' + _medicine_image(card)
                     + '<div class="consult-medicine-body"><div class="consult-medicine-heading"><div>'
                     + f'<h6>{_q(card["name"])}</h6>'
                     + f'<p class="consult-med-generic">{_q((card["example"] or {}).get("product_name") or "")}</p></div>'
                     + f'<span class="badge {cls}">{_q(badge)}</span></div>'
                     + "".join(f'<p class="consult-med-line">{line}</p>' for line in lines)
                     + f'<p class="consult-med-example">{_q(_pack_origin(card["example"] or {}))}</p></div></article>')
    return "".join(parts) + "</div>"


def _medicine_image(med: dict) -> str:
    """The real product photo; clicking it opens the product page. Broken images fall back
    to a labelled placeholder (handled by markBrokenImages in base.html)."""
    example = med.get("example") or {}
    local = str(example.get("image_path") or "")
    image = (local if re.fullmatch(r"/product-image/[a-z0-9-]+", local)
             else _https(med.get("verified_image") or example.get("image")))
    if not image:
        return ('<div class="consult-med-image-placeholder" role="img" '
                f'aria-label="No verified product image available for {_q(med["name"])}">'
                f"<span>No verified product image available<br>{_picture_search(med['name'])}</span></div>")
    product = example.get("product_name") or med["name"]
    img = (f'<img src="{escape(image, quote=True)}" alt="{escape(str(product), quote=True)} pack '
           f'({escape(str(med["name"]), quote=True)})" loading="eager" decoding="async" referrerpolicy="no-referrer">')
    link = _https(example.get("product_url"))
    if link:
        img = (f'<a class="consult-med-image-link" href="{escape(link, quote=True)}" target="_blank" '
               f'rel="noopener noreferrer" title="Open the product page">{img}</a>')
    return ('<div class="consult-med-image-wrap">' + img
            + '<span class="consult-med-image-fallback" hidden>Product image unavailable</span></div>')


def _approved_dose(med: dict, plan: dict) -> str | None:
    """Dose text only from a clinician-approved protocol draft (pending authorization)."""
    rx = plan.get("rx") or {}
    if not rx.get("eligible"):
        return None
    for item in rx.get("items") or []:
        if item.get("ingredient") == med.get("ingredient") and item.get("dose"):
            parts = [item.get(k) for k in ("strength", "dose", "frequency", "duration", "route") if item.get(k)]
            return ", ".join(str(p) for p in parts)
    return None


def _pack_dose_html(entry: dict | None) -> str:
    """What the pack says for any adult, then who to ask. Never a personal dose."""
    ask = "Ask a pharmacist. I give a personal dose only from a clinician-approved protocol."
    if not entry:
        return f"<strong>Dose:</strong> follow the package leaflet. {ask}"
    note = f' {_q(entry["note"])}' if entry.get("note") else ""
    return (f'<strong>Usual pack dose (adults, {_q(entry["for"])}):</strong> {_q(entry["dose"])}{note} '
            f'<span class="consult-med-pending">Source: {_q(entry["source"])}. If your pack says something else, follow '
            f'your pack. {ask}</span>')


def _medicine_cards(plan: dict, profile: dict | None = None) -> str:
    # Every medicine except those ruled out for this patient gets a card with its product photo.
    shown = [m for m in plan["medicines"] if m["status"] != "avoid"]
    parts = ['<div class="consult-medicine-grid" role="list">']
    for med in shown:
        badge, cls = _STATUS_BADGE[med["status"]]
        example = med.get("example") or {}
        notes = list(med.get("notes") or []) + list(med.get("cautions") or []) + list(med.get("warnings") or [])
        key_notes, more = notes[:2], notes[2:]
        dose = _approved_dose(med, plan)
        pack = pack_dose.for_card(med.get("ingredient") or med["name"], med["status"], profile or {},
                                  plan.get("told") or "", example.get("product_name") or "")
        dose_html = (f'<p class="consult-med-line"><strong>Dose:</strong> {_q(dose)} '
                     '<span class="consult-med-pending">(approved protocol, waiting for a clinician to '
                     'authorize it)</span></p>' if dose else
                     '<p class="consult-med-line"><strong>Dose:</strong> set by the prescribing doctor.</p>'
                     if med["status"] == "prescription" else
                     f'<p class="consult-med-line">{_pack_dose_html(pack)}</p>')
        ai_line = ('<p class="consult-med-ai">Suggested by the AI model (Groq) for a possible condition, then '
                   "checked against your answers by Anna's safety rules.</p>" if med.get("source") == "ai" else
                   f'<p class="consult-med-ai">Usually considered for: {_q(med["condition"].lower())}. Based on the NHS '
                   "advice, then checked against your answers.</p>" if med.get("source") == "guide" else "")
        sources = _ul(med.get("sources") or [], "consult-med-sources")
        details = _ul(more, "consult-med-notes") + (f"<strong>Sources</strong>{sources}" if sources else "")
        title = example.get("product_name") or med["name"]
        generic = f'<p class="consult-med-generic">{_q(med["name"])}</p>' if example else ""
        link = _https(example.get("product_url"))
        parts.append(
            '<article class="consult-medicine-card" role="listitem">'
            + _medicine_image(med)
            + '<div class="consult-medicine-body">'
            + f'<div class="consult-medicine-heading"><div><h6>{_q(title)}</h6>{generic}</div>'
            + f'<span class="badge {cls}">{_q(badge)}</span></div>'
            + f'<p class="consult-med-line"><strong>Used for:</strong> {_q(med["purpose"])}</p>'
            + dose_html
            + f'<p class="consult-med-line"><strong>Check first:</strong> {_q(_CHECK_FIRST[med["status"]])}</p>'
            + ai_line
            + (_ul(key_notes, "consult-med-notes") if key_notes else "")
            + (f'<details class="consult-med-more"><summary>More safety information</summary>{details}</details>'
               if details else "")
            + (f'<p class="consult-med-example">{_q(_pack_origin(example))} Any brand with the same '
               'ingredient is equivalent; this is not a brand recommendation.'
               + (f' <a href="{escape(link, quote=True)}" target="_blank" rel="noopener noreferrer">'
                  'View product page</a>' if link else "") + "</p>" if example else "")
            + '</div></article>'
        )
    parts.append("</div>")
    avoided = [m for m in plan["medicines"] if m["status"] == "avoid"]
    for med in avoided:
        reason = " ".join((med.get("notes") or [])[:1]) or "It is not suitable based on what you told me."
        parts.append(f'<p class="consult-med-avoid"><strong>{_q(med["name"])}</strong> '
                     f'<span class="badge badge-avoid">Avoid</span> {_q(reason)}</p>')
    return "".join(parts)


def _safety_summary(profile: dict, plan: dict) -> list[str]:
    lines = []
    allergies = profile["allergies"]
    if allergies["items"]:
        lines.append("Allergies you reported: " + ", ".join(allergies["items"]) + ". Medicines that conflict are "
                     "marked Avoid.")
    elif allergies["status"] != patient_profile.NONE:
        lines.append("Your allergy status is unknown and has not been treated as \"no allergies\". Tell the "
                     "pharmacist about any reaction you have had to a medicine before you buy one.")
    taken = profile["illness_medicines"]
    if taken["items"]:
        lines.append("You have already taken: " + patient_profile.describe_list(profile, "illness_medicines")
                     + ". Do not take a second product with the same ingredient.")
    elif taken["status"] not in (patient_profile.NONE, patient_profile.UNKNOWN):
        lines.append("I don't know which medicines you have already taken. Check the ingredients so you don't "
                     "take the same one twice.")
    return lines


def render_medicine_information(profile: dict, plan: dict) -> str:
    """Render the protocol-matched medicine guidance separately from the full report."""
    parts = ['<section class="consult-medicine-summary"><h5>Medicine information</h5>']
    if plan.get("emergency"):
        parts.append("<p>Medicine information is not shown because you need urgent medical assessment first.</p>")
    elif plan.get("medicines"):
        suggested = [med for med in plan["medicines"] if med.get("status") in ("option", "caution", "unverified")]
        prescribed = [med for med in plan["medicines"] if med.get("status") == "prescription"]
        if suggested:
            names = ", ".join(med["name"] for med in suggested)
            parts.append(
                f'<p class="consult-recommendation">For your symptoms, these non-prescription medicines may help: '
                f'{_q(names)}.</p>'
            )
        if prescribed:
            names = ", ".join(med["name"] for med in prescribed)
            parts.append(f'<p class="consult-recommendation">A doctor may consider these prescription medicines: '
                         f'{_q(names)}. Only a doctor can decide whether you need them.</p>')
        if plan.get("ai_medicines"):
            parts.append('<p class="consult-caveat">My reviewed care guidance has no medicine list for these '
                         'conditions, so the AI model (Groq) named the medicines a general physician usually '
                         "considers. Each one was then checked against your answers by my safety rules.</p>")
        if not (suggested or prescribed):
            parts.append(
                "<p>No new medicine is marked as a suitable option based on the information you provided. "
                "The cards below explain why.</p>"
            )
        if plan.get("adult_information"):
            caveat = ("General information for adults, not a prescription. Children need a pharmacist's or "
                      "doctor's advice. The medicine data has not been reviewed by a clinician.")
        else:
            caveat = ("General information, not a prescription. The medicine data has not been reviewed by a "
                      "clinician.")
        parts.append(f'<p class="consult-caveat">{_q(caveat)}</p>')
        parts.append(_medicine_cards(plan, profile))
    elif plan.get("pharmacy_information"):
        parts.append("<p>No specific medicine is listed in the matching care guidance. A pharmacist can advise "
                     "whether a non-prescription option is suitable.</p>")
    elif plan.get("protocol"):
        parts.append("<p>No medicine is listed in the matching care guidance; self-care is the recommended "
                     "management.</p>")
    else:
        parts.append("<p>No matching care guidance provides a specific medicine recommendation for this symptom "
                     "combination. Please ask a pharmacist or doctor.</p>")

    if plan.get("pharmacy_information"):
        parts.append(_ul(plan["pharmacy_information"]))
    safety = _safety_summary(profile, plan)
    if safety and not plan.get("emergency"):
        parts.append("<h6>Safety checks</h6>" + _ul(safety))
    parts.append("</section>")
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
    if assessment.get("emergency"):
        parts.append('<div class="consult-alert"><strong>Get urgent medical care now</strong>, because you reported '
                     f'{_q(", ".join(assessment["emergency"]))}. Call your local emergency number or go to an '
                     'emergency department.</div>')
    elif assessment.get("see_doctor_today"):
        reasons = "; ".join(assessment["see_doctor_today"])
        parts.append(f'<div class="consult-alert"><strong>Please see a doctor today</strong>, because '
                     f'{_q(reasons)}.</div>')

    summary = _in_short(assessment, plan)
    if summary:
        parts.append(summary)
    # 1. medicines (cards with product photos), 2. the rest of the care plan, 3. warning signs
    medicine_information = render_medicine_information(profile, plan)
    if medicine_information:
        parts.append(medicine_information)

    parts.append('<section class="consult-plan"><h5>Care plan'
                 + (f": {_q(plan['protocol']['title'])}" if plan.get("protocol") else "") + "</h5>")
    if plan.get("minor"):
        parts.append('<p class="consult-alert">Because you are under 18, please share this with a parent '
                     'or guardian, and let them speak to a doctor or pharmacist before any medicine is '
                     'given.</p>')
    if plan.get("emergency"):
        parts.append('<p class="consult-alert">Self-care and medicine information are not shown, because you '
                     'need urgent medical assessment first.</p>')
    if plan["self_care"]:
        parts.append("<h6>Self-care</h6>" + _ul(plan["self_care"]))
    elif not plan.get("emergency") and (assessment.get("ai_uncovered") or {}).get("self_care"):
        parts.append("<h6>Self-care</h6><p>(Written by the AI model, see Possible explanations.)</p>"
                     + _ul(assessment["ai_uncovered"]["self_care"]))
    elif not plan.get("emergency"):
        parts.append("<h6>Self-care</h6><p>My knowledge base has no verified self-care advice for this "
                     "situation. A pharmacist or doctor can advise you.</p>")
    see_soon = ["See a doctor because " + reason + "." for reason in assessment.get("see_doctor_soon") or []]
    clinician = see_soon + list(plan.get("clinician_decisions") or [])
    if clinician:
        parts.append("<h6>When to see a clinician</h6>" + _ul(clinician))
    if plan["follow_up"]:
        parts.append("<h6>Follow-up</h6>" + _ul(plan["follow_up"]))
    elif plan.get("conditional_advice"):
        parts.append("<h6>Follow-up</h6>" + _ul(plan["conditional_advice"]))
    elif not clinician:
        parts.append("<p>Please see a doctor if your symptoms continue, get worse, or you are worried.</p>")
    if plan["not_recommended"]:
        parts.append("<h6>Not recommended</h6>" + _ul(plan["not_recommended"]))
    rx = plan.get("rx") or {}
    explanation = plan.get("rx_explanation") or {}
    parts.append("<h6>Prescription</h6>")
    if rx.get("eligible"):
        parts.append(_rx_preview(rx, rx_form))
    elif explanation:
        parts.append(f'<div class="consult-blocked"><strong>{_q(explanation["headline"])}</strong>'
                     + _ul(explanation["reasons"]) + f'<p>{_q(explanation["meaning"])}</p></div>')
    parts.append("</section>")

    watch = (_ul(assessment["warning_signs"]) if assessment["warning_signs"] else
             "<p>My knowledge base has no specific warning-sign list for this. Get urgent medical care for any "
             "symptom that suddenly becomes severe, for difficulty breathing, or if you feel very unwell.</p>")
    parts.append('<section class="consult-warning"><h5>Get urgent medical care if you notice</h5>'
                 + watch + "</section>")

    parts.append(_explanations(assessment))
    view = assessment.get("warning_state") or {}
    if view.get("unclear"):
        parts.append('<section class="consult-warning"><h5>Not yet ruled out</h5>'
                     + _ul(view["unclear"]) + "<p>If you have any of these, get medical care promptly.</p></section>")

    # What the patient told me: complete, but folded away so it does not repeat the plan.
    told = ["<section><h5>About you</h5>" + _facts(profile, user_name) + "</section>",
            "<section><h5>Your symptoms</h5>" + _ul(assessment["symptom_lines"]) + "</section>"]
    if assessment["findings"]:
        told.append("<section><h5>Important findings</h5>" + _ul(assessment["findings"]) + "</section>")
    told.append(_warning_check(assessment))
    if assessment["unknown"]:
        told.append("<section><h5>Still unknown</h5>" + _ul(assessment["unknown"]) + "</section>")
    parts.append('<details class="consult-told"><summary>What you told me</summary>' + "".join(told)
                 + "</details>")

    sources = _sources(assessment, plan)
    footer = "Sources: " + "; ".join(sources) + ". " if sources else ""
    footer += ("Clinical rules and medicine data are compiled from public references and are not yet "
               "reviewed by a clinician. ") + _reasoning_note(assessment)
    parts.append(f'<p class="consult-footer">{_q(footer)}</p></div>')
    return "".join(parts)
