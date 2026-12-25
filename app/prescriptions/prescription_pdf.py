"""Prescription documents as PDF, written with the Python standard library only.

Two documents exist, and they cannot be confused:

  * render_draft()      any stored draft. Every page carries a red status banner and a
                        diagonal watermark: PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED
                        PRESCRIPTION. No clinician identity, signature or authorization
                        date appears, because none exists.
  * render_authorized() only for a prescription whose stored status is "authorized" and
                        whose content hash is intact. It names the authorizing clinician
                        and timestamp recorded by the server and prints a verification
                        code. No signature image is ever drawn.

The PDF uses the standard Helvetica fonts (WinAnsiEncoding), so text outside
Windows-1252 (for example Urdu script) is replaced with "?"; this is reported
in the document footer when it happens.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from app.prescriptions import rx_store

PAGE_W, PAGE_H = 595.28, 841.89          # A4 in points
MARGIN = 42
CONTENT_W = PAGE_W - 2 * MARGIN

# Helvetica advance widths (1/1000 em) for ASCII 32..126, from the standard AFM metrics.
_HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
         556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
         1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
         667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
         333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
         556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]


class DocumentError(RuntimeError):
    """Raised when a document cannot (or must not) be generated."""


def _char_width(ch: str) -> int:
    code = ord(ch)
    return _HELV[code - 32] if 32 <= code <= 126 else 556


def text_width(text: str, size: float, bold: bool = False) -> float:
    return sum(_char_width(c) for c in text) * size / 1000 * (1.07 if bold else 1.0)


def wrap(text: str, size: float, width: float, bold: bool = False) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        words = paragraph.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if text_width(candidate, size, bold) <= width:
                line = candidate
                continue
            if line:
                lines.append(line)
            while text_width(word, size, bold) > width and len(word) > 1:   # hard-break long tokens
                cut = len(word)
                while cut > 1 and text_width(word[:cut], size, bold) > width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            line = word
        lines.append(line)
    return lines


class _Canvas:
    def __init__(self, watermark: str | None, banner: tuple[str, str, tuple] , footer_label: str):
        self.pages: list[list[str]] = []
        self.watermark = watermark
        self.banner = banner
        self.footer_label = footer_label
        self.replaced_chars = 0
        self.y = 0.0
        self.new_page()

    # -- low level
    def _encode(self, text: str) -> str:
        data = []
        for ch in str(text):
            try:
                byte = ch.encode("cp1252")
            except UnicodeEncodeError:
                self.replaced_chars += 1
                byte = b"?"
            for b in byte:
                c = chr(b)
                if c in "\\()":
                    data.append("\\" + c)
                elif b < 32 or b > 126:
                    data.append(f"\\{b:03o}")
                else:
                    data.append(c)
        return "".join(data)

    def text(self, x, y, text, size=9.5, bold=False, color=(0, 0, 0)):
        r, g, b = color
        self.ops.append(f"BT {r:.3f} {g:.3f} {b:.3f} rg /{'F2' if bold else 'F1'} {size:.2f} Tf "
                        f"1 0 0 1 {x:.2f} {y:.2f} Tm ({self._encode(text)}) Tj ET")

    def rect(self, x, y, w, h, fill=None, stroke=None, width=0.6):
        ops = []
        if fill:
            ops.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke:
            ops.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {width:.2f} w")
        op = "B" if fill and stroke else ("f" if fill else "S")
        ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.ops.append("q " + " ".join(ops) + " Q")

    def line(self, x1, y1, x2, y2, color=(0.75, 0.78, 0.8), width=0.5):
        self.ops.append(f"q {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {width:.2f} w "
                        f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S Q")

    # -- pages
    def new_page(self):
        self.ops: list[str] = []
        self.pages.append(self.ops)
        if self.watermark:
            # Diagonal watermark across the page, drawn first so content stays legible.
            self.ops.append("q BT 0.93 0.80 0.80 rg /F2 46 Tf 0.7071 0.7071 -0.7071 0.7071 105 175 Tm "
                            f"({self._encode(self.watermark)}) Tj ET Q")
        title, subtitle, colour = self.banner
        top = PAGE_H - MARGIN
        self.rect(MARGIN, top - 44, CONTENT_W, 44, fill=colour)
        self.text(MARGIN + 10, top - 19, title, size=12.5, bold=True, color=(1, 1, 1))
        self.text(MARGIN + 10, top - 35, subtitle, size=8.6, color=(1, 1, 1))
        self.y = top - 60

    def need(self, height: float):
        if self.y - height < MARGIN + 30:
            self.new_page()

    # -- blocks
    def heading(self, text):
        self.need(30)
        self.y -= 6
        self.text(MARGIN, self.y, text.upper(), size=9.5, bold=True, color=(0.08, 0.36, 0.40))
        self.y -= 4
        self.line(MARGIN, self.y, MARGIN + CONTENT_W, self.y, color=(0.08, 0.36, 0.40), width=0.8)
        self.y -= 12

    def paragraph(self, text, size=9.2, bold=False, indent=0.0, color=(0, 0, 0), gap=3):
        for line in wrap(text, size, CONTENT_W - indent, bold):
            self.need(size + 3)
            self.text(MARGIN + indent, self.y, line, size=size, bold=bold, color=color)
            self.y -= size + 2.6
        self.y -= gap

    def bullets(self, items, size=9.0):
        for item in items:
            lines = wrap(item, size, CONTENT_W - 12)
            for index, line in enumerate(lines):
                self.need(size + 3)
                if index == 0:
                    self.text(MARGIN + 2, self.y, "-", size=size)
                self.text(MARGIN + 12, self.y, line, size=size)
                self.y -= size + 2.6
        self.y -= 3

    def fields(self, rows, label_w=150, size=9.0):
        for label, value in rows:
            lines = wrap(value, size, CONTENT_W - label_w)
            self.need(len(lines) * (size + 2.6) + 2)
            self.text(MARGIN, self.y, label, size=size, bold=True, color=(0.25, 0.28, 0.3))
            for line in lines:
                self.text(MARGIN + label_w, self.y, line, size=size)
                self.y -= size + 2.6
            self.y -= 1.5
        self.y -= 3

    def table_height(self, headers, rows, widths, size=8.4, bold_header=True):
        pad, total = 3, 0.0
        for index, cells in enumerate([headers] + rows):
            wrapped = [wrap(cell, size, w - 2 * pad, bold_header and index == 0) for cell, w in zip(cells, widths)]
            total += max(len(lines) for lines in wrapped) * (size + 2.4) + 2 * pad + 1
        return total + 6

    def table(self, headers, rows, widths, size=8.4):
        pad = 3
        def draw_row(cells, bold=False, fill=None):
            wrapped = [wrap(cell, size, w - 2 * pad, bold) for cell, w in zip(cells, widths)]
            height = max(len(lines) for lines in wrapped) * (size + 2.4) + 2 * pad + 1
            self.need(height)
            top = self.y + size
            if fill:
                self.rect(MARGIN, top - height, sum(widths), height, fill=fill)
            x = MARGIN
            for lines, w in zip(wrapped, widths):
                self.rect(x, top - height, w, height, stroke=(0.62, 0.66, 0.70), width=0.5)
                ty = top - pad - size + 1
                for line in lines:
                    self.text(x + pad, ty, line, size=size, bold=bold)
                    ty -= size + 2.4
                x += w
            self.y = top - height - size - 2
        draw_row(headers, bold=True, fill=(0.90, 0.94, 0.95))
        for row in rows:
            draw_row(row)
        self.y -= 4

    def boxed(self, lines, fill, stroke, size=9.2, bold_first=True):
        wrapped = []
        for index, text in enumerate(lines):
            for line in wrap(text, size, CONTENT_W - 16, bold_first and index == 0):
                wrapped.append((line, bold_first and index == 0))
        height = len(wrapped) * (size + 2.8) + 12
        self.need(height + 4)
        self.rect(MARGIN, self.y - height + size + 2, CONTENT_W, height, fill=fill, stroke=stroke, width=1)
        y = self.y - 3
        for line, bold in wrapped:
            self.text(MARGIN + 8, y, line, size=size, bold=bold)
            y -= size + 2.8
        self.y -= height + 6

    # -- output
    def finish(self) -> bytes:
        total = len(self.pages)
        note = f" | {self.replaced_chars} unsupported character(s) shown as ?" if self.replaced_chars else ""
        for number, ops in enumerate(self.pages, start=1):
            self.ops = ops
            self.line(MARGIN, MARGIN + 14, MARGIN + CONTENT_W, MARGIN + 14)
            self.text(MARGIN, MARGIN + 3, f"{self.footer_label}{note}", size=7.2, color=(0.35, 0.38, 0.4))
            label = f"Page {number} of {total}"
            self.text(MARGIN + CONTENT_W - text_width(label, 7.2), MARGIN + 3, label, size=7.2,
                      color=(0.35, 0.38, 0.4))
        return _assemble(self.pages)


def _assemble(pages: list[list[str]]) -> bytes:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")                     # filled in below
    pages_obj = add(b"")
    font_regular = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    font_bold = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    kids = []
    for ops in pages:
        stream = "\n".join(ops).encode("latin-1")
        content = add(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        page = add((f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                    f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> "
                    f"/Contents {content} 0 R >>").encode())
        kids.append(page)
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    objects[pages_obj - 1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                              f"/Count {len(kids)} >>").encode()
    info = add(b"<< /Producer (Anna Balla prescription module) /Title (Anna Balla prescription document) >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R /Info {info} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


# ---------------------------------------------------------------- document content

def _value(value, empty="Not recorded") -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return empty
    return str(value)


def _when(iso: str | None) -> str:
    if not iso:
        return "Not recorded"
    try:
        return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return iso


def _body(canvas: _Canvas, rx: dict, consultation: dict | None, show_approver: bool) -> None:
    draft = rx["draft"]
    patient = draft.get("patient") or {}
    clinical = draft.get("clinical") or {}
    protocol = draft.get("protocol") or {}
    approval = protocol.get("approval") or {}

    canvas.heading("Patient information")
    canvas.fields([
        ("Name", f"{_value(patient.get('name'))} ({patient.get('name_status', '')})"),
        ("Age", f"{patient['age']} years" if patient.get("age") is not None else "Not recorded"),
        ("Sex", _value(patient.get("sex"))),
        ("Weight", f"{patient['weight_kg']:g} kg" if patient.get("weight_kg") else "Not recorded"),
        ("Pregnancy / breastfeeding", _value(patient.get("pregnancy")).replace("_", " ")),
        ("Allergies", _value(patient.get("allergies"))),
        ("Long-term conditions", _value(patient.get("conditions"))),
        ("Regular medicines", _value(patient.get("regular_medicines"))),
        ("Medicines taken for this illness", _value(patient.get("illness_medicines"))),
        ("Consultation date", _when((consultation or {}).get("created_at") or draft.get("prepared_at"))),
        ("Prescription ID / version", f"{rx['id']} / v{rx['version']}"),
    ] + ([("Replaces", f"{rx['supersedes']} (earlier version, no longer valid)")] if rx.get("supersedes") else []))

    canvas.heading("Clinical information")
    canvas.fields([("Main complaint", "; ".join(clinical.get("complaint") or []) or "Not recorded")])
    if clinical.get("findings"):
        canvas.paragraph("Relevant findings (patient-reported):", bold=True, size=9)
        canvas.bullets(clinical["findings"])
    assessment = "; ".join(clinical.get("assessment") or []) or "Not recorded"
    if rx["status"] == rx_store.STATUS_AUTHORIZED and rx.get("diagnosis_confirmed"):
        status = "Working diagnosis confirmed by the authorizing clinician"
    else:
        status = clinical.get("diagnosis_status") or "Possible condition, not confirmed"
    canvas.fields([("Assessment", assessment), ("Diagnosis status", status)])

    canvas.heading("Medication")
    items = draft.get("items") or []
    if not items:
        canvas.paragraph("No medicine lines.", bold=True)
    for number, item in enumerate(items, start=1):
        rows = [["Generic medicine", _value(item.get("medicine"))],
                ["Brand", _value(item.get("brand"), "Not specified")]]
        for key, label in (("formulation", "Formulation"), ("strength", "Strength"), ("dose", "Dose"),
                           ("route", "Route"), ("frequency", "Frequency"), ("duration", "Duration")):
            rows.append([label, _value(item.get(key), "MISSING - REQUIRED FIELD")])
        for key, label in (("timing", "Timing"), ("interval", "Interval"), ("max_dose", "Maximum"),
                           ("monitoring", "Monitoring")):
            if item.get(key):
                rows.append([label, str(item[key])])
        if item.get("purpose"):
            rows.append(["Purpose", item["purpose"]])
        rows.append(["Precautions", " ".join(item.get("precautions") or []) or "None listed"])
        widths = [130, CONTENT_W - 130]
        canvas.need(canvas.table_height(["Field", "Value"], rows, widths) + 16)   # keep one medicine on one page
        canvas.paragraph(f"Medicine {number} of {len(items)}", bold=True, size=9, gap=2)
        canvas.table(["Field", "Value (copied from the approved protocol)"], rows, widths)
    for excluded in draft.get("excluded") or []:
        reasons = " ".join(r["text"] for r in excluded.get("reasons") or [])
        canvas.paragraph(f"Not included: {excluded.get('medicine')}. {reasons}", size=8.6, color=(0.45, 0.1, 0.1))

    canvas.heading("Additional information")
    if draft.get("non_medicine_management"):
        canvas.paragraph("Non-medicine management:", bold=True, size=9)
        canvas.bullets(draft["non_medicine_management"])
    if draft.get("not_recommended"):
        canvas.paragraph("Not recommended:", bold=True, size=9)
        canvas.bullets(draft["not_recommended"])
    if draft.get("follow_up"):
        canvas.paragraph("Follow-up:", bold=True, size=9)
        canvas.bullets(draft["follow_up"])
    monitoring = [f"{i['medicine']}: {i['monitoring']}" for i in draft.get("items") or [] if i.get("monitoring")]
    canvas.paragraph("Monitoring:", bold=True, size=9)
    canvas.bullets(monitoring or ["None specified by the protocol."])
    if draft.get("warning_signs"):
        canvas.paragraph("Get urgent medical care for:", bold=True, size=9)
        canvas.bullets(draft["warning_signs"])

    canvas.heading("Sources and evidence")
    canvas.fields([
        ("Treatment protocol", f"{protocol.get('title', '')} ({protocol.get('id', '')})"),
        ("Protocol version (hash)", str(protocol.get("hash", ""))[:16]),
        ("Protocol approval", (f"{approval.get('clinician')} ({approval.get('council', '')} "
                               f"{approval.get('registration', '')}), {_when(approval.get('approved_at'))}"
                               if show_approver else
                               f"Approved by a verified clinician on {_when(approval.get('approved_at'))}. "
                               "Protocol approval is not a prescription; this draft has no prescriber.")
                              if approval else "Not approved"),
    ])
    if draft.get("sources"):
        canvas.bullets([f"Source: {s}" for s in draft["sources"]], size=8.4)
    evidence = [f"{e['title']} [{e['kind']}{', matched' if e.get('matched') else ''}]" for e in draft.get("evidence") or []]
    if evidence:
        canvas.paragraph("Retrieved evidence records:", bold=True, size=8.8)
        canvas.bullets(evidence, size=8.4)
    review = draft.get("knowledge_review_status") or {}
    if review:
        canvas.paragraph("Knowledge-base review status: " + " ".join(v for v in review.values() if v),
                         size=8.2, color=(0.35, 0.38, 0.4))


def render_draft(rx: dict, consultation: dict | None = None) -> bytes:
    if not rx or not rx.get("hash_intact"):
        raise DocumentError("draft content failed its integrity check")
    status = rx["status"]
    subtitle = {
        rx_store.STATUS_PENDING: "Prepared automatically from an approved protocol. Must not be dispensed or used.",
        rx_store.STATUS_REJECTED: "REJECTED by a clinician. Must not be dispensed or used.",
        rx_store.STATUS_SUPERSEDED: "SUPERSEDED by a newer version. Must not be dispensed or used.",
        rx_store.STATUS_AUTHORIZED: "A later authorized version exists; this copy is the draft view and is not "
                                    "valid for dispensing.",
    }[status]
    canvas = _Canvas("PENDING CLINICIAN REVIEW",
                     ("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", subtitle, (0.70, 0.12, 0.12)),
                     f"Anna Balla prescription DRAFT {rx['id'][:8]} v{rx['version']} | NOT AN AUTHORIZED "
                     f"PRESCRIPTION | generated {_when(rx_store.now_utc())}")
    canvas.boxed(["Clinician review status: NOT AUTHORIZED",
                  "No clinician has authorized this prescription. It shows no prescriber, no signature and no "
                  "authorization date because none exists. A qualified clinician must review the consultation "
                  "and authorize it in the clinician portal before it can be used."],
                 fill=(1.0, 0.94, 0.94), stroke=(0.70, 0.12, 0.12))
    _body(canvas, rx, consultation, show_approver=False)
    canvas.heading("Clinician authorization")
    canvas.fields([("Status", "Pending clinician review"), ("Authorizing clinician", "None"),
                   ("Authorization date", "None"), ("Signature", "None")])
    return canvas.finish()


def render_authorized(rx: dict, clinician: dict, consultation: dict | None = None) -> bytes:
    """Final document. Refuses unless the stored record proves a genuine authorization."""
    if not rx or rx.get("status") != rx_store.STATUS_AUTHORIZED:
        raise DocumentError("prescription is not authorized")
    if not rx.get("hash_intact"):
        raise DocumentError("prescription content failed its integrity check")
    if not clinician or clinician.get("id") != rx.get("authorized_by") or not rx.get("authorized_at"):
        raise DocumentError("authorizing clinician record missing")
    code = rx_store.verification_code(rx)
    canvas = _Canvas(None, ("AUTHORIZED PRESCRIPTION",
                            f"Authorized by {clinician['full_name']} on {_when(rx['authorized_at'])}. "
                            f"Verification code {code}.", (0.05, 0.42, 0.33)),
                     f"Anna Balla prescription {rx['id'][:8]} v{rx['version']} | AUTHORIZED | verification "
                     f"code {code}")
    _body(canvas, rx, consultation, show_approver=True)
    canvas.heading("Clinician authorization")
    canvas.fields([
        ("Status", "Authorized"),
        ("Authorizing clinician", clinician["full_name"]),
        ("Registration", f"{clinician['registration_council']} {clinician['registration_number']} (registration "
                         f"checked by {clinician.get('registration_verified_by') or 'not recorded'} on "
                         f"{_when(clinician.get('registration_verified_on'))})"),
        ("Authorized at", _when(rx["authorized_at"])),
        ("Content hash", rx["content_hash"]),
        ("Verification code", code),
        ("Signature", "Electronic authorization recorded by the server. No handwritten or image signature "
                      "is reproduced on this document."),
    ])
    return canvas.finish()


def documents_dir() -> str:
    path = os.environ.get("ANNA_RX_DOCUMENTS_DIR") or os.path.join(os.path.dirname(rx_store.db_path()), "prescriptions")
    os.makedirs(path, exist_ok=True)
    return path


def write(pdf: bytes, rx: dict, kind: str) -> str:
    """Save a generated document and return its path."""
    path = os.path.join(documents_dir(), f"{rx['id']}-v{rx['version']}-{kind}.pdf")
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(pdf)
    os.replace(tmp, path)
    return path
