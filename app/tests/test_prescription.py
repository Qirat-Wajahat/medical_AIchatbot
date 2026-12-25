"""Dedicated prescription test suite (Part 11.1, sections A-G).

Every scenario drives the real Flask application through its HTTP routes with
test clients: one "browser" for the patient and one for the clinician. Nothing
in the prescription pipeline is mocked, except where a failure is deliberately
simulated (PDF generator crash, database errors, Groq timeouts).

Test data rules
  * Patients are synthetic.
  * Protocol dosing values come from test_fixtures/prescription_test_protocols.json
    and are TEST-ONLY sentinel strings, not doses. They prove that values are
    copied verbatim from an approved protocol and that gaps block drafts; they
    say nothing about clinical correctness.
  * The "approving clinician" is a synthetic test account that goes through the
    real login, registration check and approval routes. This tests the
    mechanism; it is not clinical review.

Generated PDFs are kept for inspection in test_output/prescription_documents/
(override with ANNA_TEST_OUTPUT_DIR).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from app.main import app
from app.clinical import clinical_knowledge as ck
from app.prescriptions import clinician_auth, prescription_pdf, rx_store
from app.ai import groq_responder
from app.tests.test_consultation import _auto_answer, _plain

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(_HERE, "app", "tests", "fixtures", "prescription_test_protocols.json")
REAL_PROTOCOLS = os.path.join(_HERE, "data", "clinical", "treatment_protocols.json")
OUTPUT_DIR = os.environ.get("ANNA_TEST_OUTPUT_DIR") or os.path.join(_HERE, "test_output", "prescription_documents")
PASSWORD = "synthetic-test-password-1"           # test-only account, never a real credential
CLINICIAN_NAME = "Dr Synthetic Tester"
HEADACHE = "I have a headache since this morning"


def setUpModule():
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- PDF inspection

def _unescape_pdf_string(raw: bytes) -> str:
    out = bytearray()
    i = 0
    while i < len(raw):
        byte = raw[i]
        if byte == 0x5C:                          # backslash
            nxt = raw[i + 1:i + 4]
            if nxt[:1] in (b"\\", b"(", b")"):
                out += nxt[:1]
                i += 2
                continue
            octal = re.match(rb"[0-7]{1,3}", nxt)
            if octal:
                out.append(int(octal.group(0), 8))
                i += 1 + len(octal.group(0))
                continue
        out.append(byte)
        i += 1
    return out.decode("cp1252")


def read_pdf(data: bytes) -> dict:
    """Structural validation of a PDF and extraction of its text, page by page.

    Checks the header, end marker, startxref, every cross-reference offset and the
    page count, so a malformed file fails here rather than in a viewer.
    """
    assert data.startswith(b"%PDF-1."), "missing PDF header"
    assert data.rstrip().endswith(b"%%EOF"), "missing %%EOF"
    startxref = int(re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data).group(1))
    assert data[startxref:startxref + 4] == b"xref", "startxref does not point at the xref table"
    header = re.match(rb"xref\s+0 (\d+)\s+", data[startxref:])
    count = int(header.group(1))
    entries = re.findall(rb"(\d{10}) (\d{5}) ([nf]) ", data[startxref + header.end() - 0:])[:count]
    assert len(entries) == count, "xref table incomplete"
    for number, (offset, _gen, kind) in enumerate(entries):
        if kind == b"n":
            assert data[int(offset):].startswith(f"{number} 0 obj".encode()), f"bad xref offset for object {number}"
    page_count = int(re.search(rb"/Type /Pages /Kids \[[^\]]*\] /Count (\d+)", data).group(1))
    pages = []
    for stream in re.findall(rb"stream\n(.*?)\nendstream", data, re.S):
        strings = re.findall(rb"\(((?:\\.|[^\\)])*)\) Tj", stream, re.S)
        pages.append("\n".join(_unescape_pdf_string(s) for s in strings))
    assert len(pages) == page_count, "page count does not match content streams"
    return {"pages": page_count, "page_text": pages, "text": "\n".join(pages)}


# ---------------------------------------------------------------- base case

class RxCase(unittest.TestCase):
    protocols_file = FIXTURE

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="anna-rx-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.docs_dir = os.path.join(OUTPUT_DIR, self.id().split(".")[-1])
        env = patch.dict(os.environ, {"ANNA_DB_PATH": os.path.join(self.tmp, "rx.db"), "GROQ_LLM_ENABLED": "0",
                                      "ANNA_RX_DOCUMENTS_DIR": self.docs_dir})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(ck.reload)
        self.use_protocols(self.protocols_file)
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        groq_responder.guard.reset()
        self.patient = app.test_client()
        self.doctor = app.test_client()
        self.raw: list[str] = []
        self.questions: list[str] = []

    def use_protocols(self, path: str):
        patcher = patch.object(ck, "PROTOCOLS_PATH", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        ck.reload()

    def protocols_variant(self, mutate) -> str:
        """Write a modified copy of the test fixture and load it."""
        with open(FIXTURE, encoding="utf-8") as handle:
            data = json.load(handle)
        mutate(data)
        path = os.path.join(self.tmp, "protocols-variant.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        self.use_protocols(path)
        return path

    @staticmethod
    def fixture_protocol(protocol_id: str, path: str | None = None) -> dict:
        with open(path or FIXTURE, encoding="utf-8") as handle:
            return next(p for p in json.load(handle)["protocols"] if p["id"] == protocol_id)

    # -- clinician side
    def make_clinician(self, username="dr.synthetic", verified=True, name=CLINICIAN_NAME) -> int:
        clinician_id = clinician_auth.register_clinician(username, PASSWORD, name, "TEST-COUNCIL",
                                                         f"TEST-REG-{username}")
        if verified:
            rx_store.record_registration_check(clinician_id, "Synthetic Test Admin")
        return clinician_id

    def login(self, client=None, username="dr.synthetic", password=PASSWORD):
        response = (client or self.doctor).post("/clinician/login", data={"username": username, "password": password})
        return response

    @staticmethod
    def csrf_of(html: str) -> str:
        return re.search(r'name="csrf" value="([^"]+)"', html).group(1)

    def approve(self, protocol_id: str, client=None, password=PASSWORD):
        client = client or self.doctor
        page = client.get("/clinician/protocols").get_data(as_text=True)
        protocol = next(p for p in ck.protocols()["protocols"] if p["id"] == protocol_id)
        return client.post(f"/clinician/protocols/{protocol_id}/approve",
                           data={"csrf": self.csrf_of(page), "password": password, "attest": "yes",
                                 "content_hash": ck.protocol_hash(protocol)})

    def clinician_ready(self, *protocol_ids: str) -> int:
        clinician_id = self.make_clinician()
        self.assertEqual(self.login().status_code, 302)
        for protocol_id in protocol_ids or ("adult_headache",):
            response = self.approve(protocol_id)
            self.assertEqual(response.status_code, 302)
            self.assertNotIn("error=", response.location)
        return clinician_id

    # -- patient side
    def say(self, message: str) -> str:
        response = self.patient.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True)[:300])
        raw = response.get_json()["messages"][-1]["text"]
        self.raw.append(raw)
        return _plain(raw)

    def answer_for(self, question: str, overrides: dict) -> str:
        q = question.lower()
        for needle, answer in overrides.items():
            if needle in q:
                return answer
        if "medicine for these" in q:
            return "No."
        if "allergies to medicines" in q:
            return "No known allergies."
        return _auto_answer(question)

    def complete(self, opening=HEADACHE, overrides=None, max_turns=30) -> str:
        """Answer every question until the final card. opening=None resumes from the last reply."""
        overrides = overrides or {}
        reply = self.say(opening) if opening is not None else _plain(self.raw[-1])
        for _ in range(max_turns):
            if "consult-card" in self.raw[-1] and "I have everything" in reply:
                return self.raw[-1]
            questions = re.findall(r"[^.!?]*\?", reply)
            if not questions:
                return self.raw[-1]          # stopped asking (e.g. urgent advice)
            self.questions.append(questions[-1].strip())
            reply = self.say(self.answer_for(questions[-1], overrides))
        self.fail("consultation did not finish")

    def session(self) -> dict:
        with self.patient.session_transaction() as sess:
            return json.loads(json.dumps(dict(sess)))

    def patient_csrf(self) -> str:
        with self.patient.session_transaction() as sess:
            return clinician_auth.csrf_token(sess)

    def request_draft(self, csrf: str | None = None):
        return self.patient.post("/prescriptions/draft", data={"csrf": csrf or self.patient_csrf()})

    def draft_from_card(self, raw: str) -> dict:
        self.assertIn("rx-request", raw, "the card offers no prescription draft")
        response = self.request_draft(self.csrf_of(raw))
        self.assertEqual(response.status_code, 302, response.get_data(as_text=True)[:500])
        rx_id = response.location.rsplit("/", 1)[-1]
        rx = rx_store.prescription(rx_id)
        self.assertIsNotNone(rx)
        return rx

    def blocked_codes(self, response) -> list[str]:
        self.assertEqual(response.status_code, 409, response.get_data(as_text=True)[:500])
        return re.findall(r'data-code="([A-Z_]+)"', response.get_data(as_text=True))

    def fetch_pdf(self, path: str, client=None) -> tuple[dict, bytes]:
        response = (client or self.patient).get(path)
        if response.status_code != 200:
            self.fail(f"{path}: {response.status_code} {response.get_data(as_text=True)[:300]}")
        self.assertEqual(response.mimetype, "application/pdf")
        return read_pdf(response.data), response.data

    # -- dosage validation (Part 11.1 F)
    def assert_items_match_protocol(self, draft: dict, protocol_id: str, expected_ingredients: list[str],
                                    protocol_path: str | None = None):
        protocol = self.fixture_protocol(protocol_id, protocol_path)
        options = {o["ingredient"]: o for o in protocol["medicine_options"]}
        self.assertEqual([i["ingredient"] for i in draft["items"]], expected_ingredients)
        for item in draft["items"]:
            option = options[item["ingredient"]]
            self.assertEqual(item["medicine"], ck.generic_name(item["ingredient"]))   # verified medicine record
            for field in ck.DOSING_FIELDS:
                expected = option.get(field)
                expected = expected if (expected is not None and str(expected).strip()) else None
                self.assertEqual(item[field], expected, f"{item['ingredient']}.{field} differs from the protocol")
        self.assertEqual(draft["protocol"]["id"], protocol_id)
        self.assertEqual(draft["protocol"]["hash"], ck.protocol_hash(
            next(p for p in ck.protocols()["protocols"] if p["id"] == protocol_id)))

    def assert_pdf_items_exact(self, text: str, draft: dict):
        for item in draft["items"]:
            for field in ck.DOSING_FIELDS:
                if item.get(field):
                    self.assertIn(str(item[field]), text, f"{item['ingredient']}.{field} not printed verbatim")


# ================================================================ A. complete workflow

class EndToEndWorkflowTests(RxCase):
    def test_A_complete_consultation_to_authorized_prescription(self):
        clinician_id = self.clinician_ready("adult_headache")

        # 1-2 new consultation and greeting
        home = self.patient.get("/?reset=1")
        self.assertEqual(home.status_code, 200)
        greeting = self.say("Hello")
        self.assertIn("tell me what health problems", greeting)

        # 3-7 complaint, symptoms, follow-up questions, history, profile
        raw = self.complete()
        session = self.session()
        symptoms = session["symptom_record"]["symptoms"]
        self.assertEqual([k for k, e in symptoms.items() if e["status"] == "present"], ["headache"])
        # Unasked associated symptoms are not silently recorded as absent.
        self.assertEqual(set(symptoms), {"headache"})
        asked = " | ".join(self.questions).lower()
        for expected in ("stiff neck", "how old", "allergies", "medicines regularly",
                         "long-term medical conditions"):
            self.assertIn(expected, asked)
        self.assertNotIn("mild, moderate or severe", asked)
        profile = session["consultation"]["profile"]
        self.assertEqual(profile["age"], 32)
        self.assertEqual(profile["allergies"]["status"], "none")
        self.assertEqual(profile["name"], "Ahmed Raza")

        # 8 clinical reasoning, 11 eligibility, 12 safety -> preview in the card
        plain = _plain(raw)
        self.assertIn("A tension-type headache or migraine", plain)
        self.assertIn("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", plain)
        self.assertIn("TEST-ONLY-DOSE-P", plain)

        # 13 draft prepared and stored
        rx = self.draft_from_card(raw)
        self.assertEqual(rx["status"], rx_store.STATUS_PENDING)
        self.assertIsNone(rx["authorized_by"])
        self.assertTrue(rx["hash_intact"])
        draft = rx["draft"]
        self.assert_items_match_protocol(draft, "adult_headache", ["paracetamol", "ibuprofen"])

        # 9-10 evidence and medicine records retrieved
        evidence = {e["id"]: e for e in draft["evidence"]}
        for pid in ("pattern:primary_headache", "protocol:adult_headache", "medicine:paracetamol",
                    "medicine:ibuprofen"):
            self.assertIn(pid, evidence)
            self.assertTrue(evidence[pid]["matched"])
            self.assertTrue(evidence[pid]["sources"], f"{pid} has no source reference")

        # 14-15 draft page and document, visibly pending
        page = self.patient.get(f"/prescriptions/{rx['id']}").get_data(as_text=True)
        self.assertIn("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", page)
        pdf, data = self.fetch_pdf(f"/prescriptions/{rx['id']}/draft.pdf")
        path = os.path.join(self.docs_dir, f"{rx['id']}-v1-draft.pdf")
        self.assertTrue(os.path.exists(path))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), data)
        for page_text in pdf["page_text"]:
            self.assertIn("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", page_text)
            self.assertIn("PENDING CLINICIAN REVIEW", page_text)
        self.assertIn("Ahmed Raza", pdf["text"])
        self.assertIn("32 years", pdf["text"])
        self.assertIn("Paracetamol (acetaminophen)", pdf["text"])
        self.assert_pdf_items_exact(pdf["text"], draft)
        self.assertNotIn(CLINICIAN_NAME, pdf["text"])
        self.assertNotIn("AUTHORIZED PRESCRIPTION", pdf["text"].replace("NOT AN AUTHORIZED PRESCRIPTION", ""))
        self.assertIn("Signature\nNone", pdf["text"])
        self.assertNotIn("MISSING", pdf["text"])

        # no final document before authorization
        self.assertEqual(self.patient.get(f"/prescriptions/{rx['id']}/authorized.pdf").status_code, 409)

        # 16 clinician authorization through the portal
        review = self.doctor.get(f"/clinician/prescriptions/{rx['id']}").get_data(as_text=True)
        self.assertIn("Authorize prescription", review)
        response = self.doctor.post(f"/clinician/prescriptions/{rx['id']}/authorize",
                                    data={"csrf": self.csrf_of(review), "password": PASSWORD, "attest": "yes",
                                          "content_hash": rx["content_hash"]})
        self.assertEqual(response.status_code, 302)
        final = rx_store.prescription(rx["id"])
        self.assertEqual(final["status"], rx_store.STATUS_AUTHORIZED)
        self.assertEqual(final["authorized_by"], clinician_id)
        self.assertTrue(final["authorized_at"])

        pdf, _ = self.fetch_pdf(f"/prescriptions/{rx['id']}/authorized.pdf")
        self.assertTrue(os.path.exists(os.path.join(self.docs_dir, f"{rx['id']}-v1-authorized.pdf")))
        self.assertIn("AUTHORIZED PRESCRIPTION", pdf["text"])
        self.assertNotIn("PENDING CLINICIAN REVIEW", pdf["text"])
        self.assertIn(CLINICIAN_NAME, pdf["text"])
        self.assertIn(rx_store.verification_code(final), pdf["text"])
        self.assertIn(final["content_hash"], pdf["text"])
        self.assert_pdf_items_exact(pdf["text"], final["draft"])
        self.assertTrue(rx_store.verify_audit_chain())


# ================================================================ B. scenarios

class PrescriptionScenarioTests(RxCase):
    def test_B01_sufficient_information_and_approved_protocol(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["paracetamol", "ibuprofen"])
        self.assertEqual(rx["draft"]["excluded"], [])

    def test_B02_missing_patient_information_blocks(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(overrides={"how old": "I'd rather not say."})
        self.assertNotIn("rx-request", raw)
        self.assertIn("Your age is not known.", _plain(raw))
        self.assertIn("AGE_UNKNOWN", self.blocked_codes(self.request_draft()))
        self.assertEqual(rx_store.prescriptions(), [])

    def test_B03_unknown_allergy_status_blocks(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(overrides={"allergies to medicines": "I'm not sure."})
        self.assertNotIn("rx-request", raw)
        self.assertIn("ALLERGIES_UNKNOWN", self.blocked_codes(self.request_draft()))

    def test_B04_known_allergy_excludes_that_medicine(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete(overrides={"allergies to medicines": "I'm allergic to paracetamol."}))
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["ibuprofen"])
        excluded = rx["draft"]["excluded"][0]
        self.assertEqual(excluded["ingredient"], "paracetamol")
        self.assertIn("allergy to paracetamol", excluded["reasons"][0]["text"])
        pdf, _ = self.fetch_pdf(f"/prescriptions/{rx['id']}/draft.pdf")
        self.assertIn("allergy to paracetamol", pdf["text"])
        self.assertNotIn("TEST-ONLY-DOSE-P", pdf["text"])           # excluded line has no dosing printed
        self.assert_pdf_items_exact(pdf["text"], rx["draft"])

    def test_B05_drug_interaction_excludes_the_interacting_medicine(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete(overrides={"medicines regularly": "Yes, I take warfarin daily."}))
        self.assertIn("warfarin", rx["draft"]["patient"]["regular_medicines"].lower())
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["paracetamol"])
        reasons = " ".join(r["text"] for r in rx["draft"]["excluded"][0]["reasons"])
        self.assertEqual(rx["draft"]["excluded"][0]["ingredient"], "ibuprofen")
        self.assertIn("blood thinner", reasons)

    def test_B06_same_active_ingredient_already_taken(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete(overrides={"medicine for these": "I took Panadol this morning."}))
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["ibuprofen"])
        excluded = rx["draft"]["excluded"][0]
        self.assertEqual(excluded["ingredient"], "paracetamol")
        self.assertEqual(excluded["reasons"][0]["code"], "SAFETY_ALREADY_TAKEN")
        self.assertIn("Panadol", excluded["reasons"][0]["text"])

    def test_B07a_protocol_does_not_apply_pregnancy(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(overrides={"pregnant or breastfeeding": "I am pregnant."})
        self.assertNotIn("rx-request", raw)
        self.assertIn("POPULATION_PREGNANCY", self.blocked_codes(self.request_draft()))

    def test_B07b_protocol_does_not_apply_age(self):
        def mutate(data):
            next(p for p in data["protocols"] if p["id"] == "adult_headache")["eligibility"]["max_age_years"] = 60
        self.protocols_variant(mutate)
        self.clinician_ready("adult_headache")
        self.complete(overrides={"how old": "70"})
        self.assertIn("POPULATION_AGE", self.blocked_codes(self.request_draft()))

    def test_B08a_incomplete_dosage_excludes_that_line(self):
        def mutate(data):
            p = next(p for p in data["protocols"] if p["id"] == "adult_headache")
            p["medicine_options"][0]["duration"] = None
        path = self.protocols_variant(mutate)
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["ibuprofen"], protocol_path=path)
        reason = rx["draft"]["excluded"][0]["reasons"][0]
        self.assertEqual(reason["code"], "DOSE_INCOMPLETE")
        self.assertIn("duration", reason["text"])

    def test_B08b_incomplete_dosage_everywhere_blocks(self):
        def mutate(data):
            p = next(p for p in data["protocols"] if p["id"] == "adult_headache")
            p["medicine_options"][0]["dose"] = None
            p["medicine_options"][1]["route"] = ""
        self.protocols_variant(mutate)
        self.clinician_ready("adult_headache")
        raw = self.complete()
        self.assertNotIn("rx-request", raw)
        self.assertIn("NO_SUITABLE_MEDICINE", self.blocked_codes(self.request_draft()))

    def test_B09a_no_approved_protocol(self):
        self.make_clinician()                       # clinician exists but approved nothing
        raw = self.complete()
        self.assertIn("No qualified clinician has authorized", _plain(raw))
        self.assertIn("PROTOCOL_NOT_APPROVED", self.blocked_codes(self.request_draft()))

    def test_B09b_no_protocol_for_the_condition(self):
        self.clinician_ready("adult_headache")
        raw = self.complete("I have an itchy rash on my arm since yesterday")
        self.assertIn("no treatment protocol in my knowledge base", _plain(raw))
        self.assertIn("NO_PROTOCOL", self.blocked_codes(self.request_draft()))

    def test_B09c_real_repository_protocols_never_produce_drafts(self):
        self.use_protocols(REAL_PROTOCOLS)
        self.clinician_ready("adult_headache")      # even approved: the real file has no dosing at all
        self.complete()
        self.assertIn("NO_SUITABLE_MEDICINE", self.blocked_codes(self.request_draft()))

    def test_B10_medication_not_clinically_indicated(self):
        def mutate(data):
            data["protocols"].append({"id": "test_skin_no_medicine", "title": "TEST-ONLY itchy rash, self-care only",
                                      "applies_to_patterns": ["skin_irritation"], "review_due": "2099-12-31",
                                      "eligibility": {"min_age_years": 18}, "supportive_care": ["TEST-ONLY self-care"],
                                      "medicine_options": [], "not_recommended": [], "follow_up": [],
                                      "sources": ["TEST fixture"]})
        self.protocols_variant(mutate)
        self.clinician_ready("test_skin_no_medicine")
        raw = self.complete("I have an itchy rash on my arm since yesterday")
        self.assertIn(prescription_text("NOT_INDICATED"), _plain(raw))
        self.assertIn("NOT_INDICATED", self.blocked_codes(self.request_draft()))

    def test_B11_child_or_teenager(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(overrides={"how old": "15"})
        self.assertNotIn("rx-request", raw)
        self.assertIn("MINOR", self.blocked_codes(self.request_draft()))

    def test_B12_relevant_existing_condition(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete(overrides={"long-term medical conditions": "I have asthma."}))
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["paracetamol"])
        excluded = rx["draft"]["excluded"][0]
        self.assertEqual(excluded["ingredient"], "ibuprofen")
        self.assertIn("asthma", excluded["reasons"][0]["text"].lower())

    def test_B13_possible_emergency(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(overrides={"stiff neck": "Yes."})
        plain = _plain(raw)
        # A stiff neck with a headache is an emergency-level sign (NHS: possible meningitis).
        self.assertIn("emergency", plain)
        self.assertNotIn("rx-request", raw)
        self.assertIn("EMERGENCY", self.blocked_codes(self.request_draft()))
        self.assertEqual(rx_store.prescriptions(), [])

    def test_B14a_contradictory_answers(self):
        self.clinician_ready("adult_headache")
        self.complete()
        self.say("I'm allergic to penicillin.")
        codes = self.blocked_codes(self.request_draft())
        self.assertIn("CONTRADICTORY_ANSWERS", codes)

    def test_B14b_conflicting_possible_conditions(self):
        self.clinician_ready("adult_headache", "adult_allergic_rhinitis")
        self.complete("I have a headache and I keep sneezing since this morning")
        self.assertIn("CONFLICTING_CONDITIONS", self.blocked_codes(self.request_draft()))

    def test_B15_medicine_information_cannot_be_verified(self):
        def mutate(data):
            p = next(p for p in data["protocols"] if p["id"] == "adult_headache")
            p["medicine_options"][0]["ingredient"] = "test-only-unlisted-medicine"
            p["medicine_options"][1]["formulation"] = "TEST-ONLY eye ointment"
        self.protocols_variant(mutate)
        self.clinician_ready("adult_headache")
        self.complete()
        response = self.request_draft()
        self.assertIn("NO_SUITABLE_MEDICINE", self.blocked_codes(response))
        body = response.get_data(as_text=True)
        self.assertIn("has no verified medicine record", body)
        self.assertIn("does not match the medicine record", body)

    def test_B16_document_generator_failure(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        with patch.object(prescription_pdf, "render_draft", side_effect=RuntimeError("simulated generator crash")):
            response = self.patient.get(f"/prescriptions/{rx['id']}/draft.pdf")
        self.assertEqual(response.status_code, 500)
        self.assertIn("could not be created", response.get_data(as_text=True))
        self.assertEqual(rx_store.prescription(rx["id"])["status"], rx_store.STATUS_PENDING)   # nothing lost
        self.fetch_pdf(f"/prescriptions/{rx['id']}/draft.pdf")                                 # recovers

    def test_B17_clinician_authorization_missing(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        response = self.patient.get(f"/prescriptions/{rx['id']}/authorized.pdf")
        self.assertEqual(response.status_code, 409)
        self.assertIn("has not been authorized", response.get_data(as_text=True))
        with self.assertRaises(prescription_pdf.DocumentError):
            prescription_pdf.render_authorized(rx, rx_store.clinician(1))

    def test_B18_unauthorized_user_cannot_approve(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        form = {"password": PASSWORD, "attest": "yes", "content_hash": rx["content_hash"]}
        # the patient who owns the draft
        response = self.patient.post(f"/clinician/prescriptions/{rx['id']}/authorize",
                                     data=dict(form, csrf=self.patient_csrf()))
        self.assertEqual(response.status_code, 401)
        # an anonymous visitor
        response = app.test_client().post(f"/clinician/prescriptions/{rx['id']}/authorize", data=form)
        self.assertEqual(response.status_code, 401)
        # a clinician whose registration nobody has checked
        self.make_clinician("dr.unchecked", verified=False, name="Dr Unchecked")
        other = app.test_client()
        self.assertEqual(self.login(other, "dr.unchecked").status_code, 302)
        page = other.get(f"/clinician/prescriptions/{rx['id']}").get_data(as_text=True)
        response = other.post(f"/clinician/prescriptions/{rx['id']}/authorize", data=dict(form, csrf=self.csrf_of(page)))
        self.assertEqual(response.status_code, 403)
        # a verified clinician with the wrong password, and without a CSRF token
        page = self.doctor.get(f"/clinician/prescriptions/{rx['id']}").get_data(as_text=True)
        response = self.doctor.post(f"/clinician/prescriptions/{rx['id']}/authorize",
                                    data=dict(form, password="wrong-password-123", csrf=self.csrf_of(page)))
        self.assertEqual(response.status_code, 403)
        response = self.doctor.post(f"/clinician/prescriptions/{rx['id']}/authorize", data=form)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(rx_store.prescription(rx["id"])["status"], rx_store.STATUS_PENDING)
        refusals = [e for e in rx_store.audit_entries(f"rx:{rx['id']}") if e["action"] == "authorization_refused"]
        self.assertEqual(len(refusals), 2)


def prescription_text(code: str) -> str:
    from app.prescriptions import prescription_engine
    return prescription_engine.TEXT[code]


# ================================================================ D. authorization

class AuthorizationTests(RxCase):
    def setUp(self):
        super().setUp()
        self.clinician_id = self.clinician_ready("adult_headache")
        self.rx = self.draft_from_card(self.complete())

    def authorize(self, rx_id, client=None, **overrides):
        client = client or self.doctor
        with client.session_transaction() as sess:
            csrf = clinician_auth.csrf_token(sess)
        data = {"csrf": csrf, "password": PASSWORD, "attest": "yes",
                "content_hash": rx_store.prescription(rx_id)["content_hash"]}
        data.update(overrides)
        return client.post(f"/clinician/prescriptions/{rx_id}/authorize", data=data)

    def test_D1_pending_cannot_be_represented_as_authorized(self):
        with self.assertRaises(sqlite3.DatabaseError):
            with rx_store.connection(write=True) as conn:
                conn.execute("UPDATE prescriptions SET status = 'authorized' WHERE id = ?", (self.rx["id"],))
        with self.assertRaises(prescription_pdf.DocumentError):
            prescription_pdf.render_authorized(self.rx, rx_store.clinician(self.clinician_id))
        pdf, _ = self.fetch_pdf(f"/prescriptions/{self.rx['id']}/draft.pdf")
        self.assertNotIn("AUTHORIZED PRESCRIPTION", pdf["text"].replace("NOT AN AUTHORIZED PRESCRIPTION", ""))
        verify = self.patient.get(f"/prescriptions/verify/{self.rx['id'][:8]}-{self.rx['content_hash'][:12]}")
        self.assertIn("Not valid for dispensing", verify.get_data(as_text=True))

    def test_D2_unauthenticated_user_cannot_approve(self):
        response = app.test_client().post(f"/clinician/prescriptions/{self.rx['id']}/authorize",
                                          data={"password": PASSWORD, "attest": "yes",
                                                "content_hash": self.rx["content_hash"]})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(rx_store.prescription(self.rx["id"])["status"], rx_store.STATUS_PENDING)

    def test_D3_D4_D5_genuine_verifiable_clinician_and_timestamp(self):
        before = rx_store.now_utc()
        self.assertEqual(self.authorize(self.rx["id"], confirm_diagnosis="yes").status_code, 302)
        rx = rx_store.prescription(self.rx["id"])
        self.assertEqual(rx["authorized_by"], self.clinician_id)
        self.assertGreaterEqual(rx["authorized_at"], before)
        self.assertEqual(rx["diagnosis_confirmed"], 1)
        entry = [e for e in rx_store.audit_entries(f"rx:{rx['id']}") if e["action"] == "prescription_authorized"][0]
        self.assertEqual(entry["actor"], f"clinician:{self.clinician_id}")
        self.assertEqual(json.loads(entry["details_json"])["content_hash"], rx["content_hash"])
        self.assertTrue(rx_store.verify_audit_chain())
        page = app.test_client().get(f"/prescriptions/verify/{rx_store.verification_code(rx)}").get_data(as_text=True)
        self.assertIn("Valid authorized prescription", page)
        self.assertIn(CLINICIAN_NAME, page)
        self.assertNotIn("Ahmed Raza", page)                     # no patient data on the public page
        self.assertEqual(app.test_client().get("/prescriptions/verify/00000000-000000000000").status_code, 404)
        with self.assertRaises(sqlite3.DatabaseError):           # the audit log cannot be rewritten
            with rx_store.connection(write=True) as conn:
                conn.execute("UPDATE audit_log SET actor = 'someone else'")

    def test_D6_authorized_prescription_is_immutable_and_amended_auditably(self):
        self.authorize(self.rx["id"])
        with self.assertRaises(sqlite3.DatabaseError):
            with rx_store.connection(write=True) as conn:
                conn.execute("UPDATE prescriptions SET draft_json = '{}' WHERE id = ?", (self.rx["id"],))
        with self.assertRaises(sqlite3.DatabaseError):
            with rx_store.connection(write=True) as conn:
                conn.execute("UPDATE prescriptions SET authorized_by = NULL WHERE id = ?", (self.rx["id"],))
        with self.assertRaises(sqlite3.DatabaseError):
            with rx_store.connection(write=True) as conn:
                conn.execute("DELETE FROM prescriptions WHERE id = ?", (self.rx["id"],))
        page = self.doctor.get(f"/clinician/prescriptions/{self.rx['id']}").get_data(as_text=True)
        response = self.doctor.post(f"/clinician/prescriptions/{self.rx['id']}/amend",
                                    data={"csrf": self.csrf_of(page), "password": PASSWORD, "remove": "ibuprofen",
                                          "note": "TEST: remove ibuprofen"})
        self.assertEqual(response.status_code, 302)
        new_id = response.location.rsplit("/", 1)[-1]
        old, new = rx_store.prescription(self.rx["id"]), rx_store.prescription(new_id)
        self.assertEqual(old["status"], rx_store.STATUS_SUPERSEDED)
        self.assertEqual(old["authorized_by"], self.clinician_id)        # history kept
        self.assertEqual((new["status"], new["version"], new["supersedes"]), (rx_store.STATUS_PENDING, 2, old["id"]))
        self.assertEqual([i["ingredient"] for i in new["draft"]["items"]], ["paracetamol"])
        self.assertEqual(self.patient.get(f"/prescriptions/{old['id']}/authorized.pdf").status_code, 409)
        verify = self.patient.get(f"/prescriptions/verify/{rx_store.verification_code(old)}").get_data(as_text=True)
        self.assertIn("Not valid for dispensing", verify)
        actions = [e["action"] for e in rx_store.audit_entries(f"rx:{old['id']}")]
        self.assertIn("prescription_amended", actions)
        self.assertEqual(self.authorize(new_id).status_code, 302)
        pdf, _ = self.fetch_pdf(f"/prescriptions/{new_id}/authorized.pdf", client=self.doctor)
        self.assertIn("TEST-ONLY-DOSE-P", pdf["text"])
        self.assertNotIn("TEST-ONLY-DOSE-I", pdf["text"].split("Not included")[0])
        self.assertIn(f"Replaces\n{old['id']}", pdf["text"])
        self.assertIn("Removed by clinician: TEST: remove ibuprofen", pdf["text"])

    def test_D7_incomplete_prescription_cannot_be_finalized(self):
        draft = copy.deepcopy(self.rx["draft"])
        draft["items"][0]["dose"] = None
        broken = rx_store.create_draft({"profile": {}}, draft, rx_store.new_access_token())
        response = self.authorize(broken["id"])
        self.assertEqual(response.status_code, 422)
        self.assertIn("incomplete", response.get_data(as_text=True))
        self.assertEqual(rx_store.prescription(broken["id"])["status"], rx_store.STATUS_PENDING)

    def test_D8_final_document_reflects_the_approved_version(self):
        response = self.authorize(self.rx["id"], content_hash="0" * 64)        # stale/forged version
        self.assertEqual(response.status_code, 409)
        self.assertEqual(rx_store.prescription(self.rx["id"])["status"], rx_store.STATUS_PENDING)
        self.assertEqual(self.authorize(self.rx["id"]).status_code, 302)
        self.assertEqual(self.authorize(self.rx["id"]).status_code, 409)        # cannot authorize twice
        rx = rx_store.prescription(self.rx["id"])
        pdf, _ = self.fetch_pdf(f"/prescriptions/{rx['id']}/authorized.pdf")
        self.assertIn(rx["content_hash"], pdf["text"])
        self.assert_pdf_items_exact(pdf["text"], rx["draft"])
        self.assertIn("Possible condition (AI-generated assessment, not confirmed by a clinician)", pdf["text"])

    def test_attestation_is_required(self):
        response = self.authorize(self.rx["id"], attest="")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(rx_store.prescription(self.rx["id"])["status"], rx_store.STATUS_PENDING)

    def test_rejection_is_recorded_and_blocks_authorization(self):
        page = self.doctor.get(f"/clinician/prescriptions/{self.rx['id']}").get_data(as_text=True)
        response = self.doctor.post(f"/clinician/prescriptions/{self.rx['id']}/reject",
                                    data={"csrf": self.csrf_of(page), "reason": "TEST: needs examination"})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.authorize(self.rx["id"]).status_code, 409)
        view = self.patient.get(f"/prescriptions/{self.rx['id']}").get_data(as_text=True)
        self.assertIn("REJECTED BY A CLINICIAN", view)

    def test_protocol_edit_voids_its_approval(self):
        def mutate(data):
            next(p for p in data["protocols"] if p["id"] == "adult_headache")["supportive_care"].append("TEST edit")
        self.protocols_variant(mutate)
        self.patient = app.test_client()
        self.complete()
        self.assertIn("PROTOCOL_NOT_APPROVED", self.blocked_codes(self.request_draft()))


# ================================================================ F. dosage validation and the LLM

class DosageAndLanguageModelTests(RxCase):
    def test_F_language_model_cannot_change_protocol_dosing(self):
        self.clinician_ready("adult_headache")
        unsafe = "You have a migraine. Take 1000 mg paracetamol every 2 hours for 10 days."
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.main.generate_conversational_response", return_value=unsafe) as groq:
                raw = self.complete()
                calls_before = groq.call_count
                rx = self.draft_from_card(raw)
                self.assertEqual(groq.call_count, calls_before, "the draft step must not call the language model")
        self.assertTrue(groq.called)
        self.assertFalse(any("1000 mg" in r for r in self.raw))
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["paracetamol", "ibuprofen"])
        self.assertNotIn("1000 mg", json.dumps(rx["draft"]))
        pdf, _ = self.fetch_pdf(f"/prescriptions/{rx['id']}/draft.pdf")
        self.assertNotIn("1000 mg", pdf["text"])

    def test_F_groq_timeout_does_not_break_the_workflow(self):
        self.clinician_ready("adult_headache")
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen", side_effect=socket.timeout("simulated timeout")) as call:
                rx = self.draft_from_card(self.complete())
        self.assertTrue(call.called)
        self.assert_items_match_protocol(rx["draft"], "adult_headache", ["paracetamol", "ibuprofen"])


# ================================================================ G. failure handling

class FailureHandlingTests(RxCase):
    def test_G_missing_knowledge_records(self):
        self.clinician_ready("adult_headache")
        with patch.object(ck, "RULES_PATH", os.path.join(self.tmp, "missing-rules.json")):
            ck.reload()
            raw = self.complete()
            self.assertIn("has no reliable pattern for headache", _plain(raw))
            self.assertIn("NO_CONDITION", self.blocked_codes(self.request_draft()))
        ck.reload()

    def test_G_missing_treatment_protocols(self):
        self.use_protocols(os.path.join(self.tmp, "missing-protocols.json"))
        self.make_clinician()
        self.complete()
        self.assertIn("NO_PROTOCOL", self.blocked_codes(self.request_draft()))

    def test_G_outdated_protocol(self):
        def mutate(data):
            next(p for p in data["protocols"] if p["id"] == "adult_headache")["review_due"] = "2020-01-01"
        self.protocols_variant(mutate)
        self.clinician_ready("adult_headache")
        self.complete()
        self.assertIn("PROTOCOL_OUTDATED", self.blocked_codes(self.request_draft()))

    def test_G_database_unreadable(self):
        self.clinician_ready("adult_headache")
        broken_dir = os.path.join(self.tmp, "db-is-a-directory")
        os.makedirs(broken_dir)
        with patch.dict(os.environ, {"ANNA_DB_PATH": broken_dir}):
            raw = self.complete()
            self.assertIn("prescription service is unavailable", _plain(raw))
            self.assertIn("DB_UNAVAILABLE", self.blocked_codes(self.request_draft()))
            self.assertEqual(self.patient.post("/chat", json={"message": "thanks"}).status_code, 200)

    def test_G_database_write_failure_preserves_the_consultation(self):
        self.clinician_ready("adult_headache")
        raw = self.complete()
        record_before = self.session()["symptom_record"]
        with patch.object(rx_store, "create_draft", side_effect=rx_store.StoreError("simulated write failure")):
            response = self.request_draft(self.csrf_of(raw))
        self.assertEqual(response.status_code, 503)
        self.assertIn("consultation is still in this conversation", response.get_data(as_text=True))
        self.assertEqual(self.session()["symptom_record"], record_before)
        self.draft_from_card(raw)                       # retry succeeds

    def test_G_interrupted_consultation(self):
        self.clinician_ready("adult_headache")
        self.say(HEADACHE)
        codes = self.blocked_codes(self.request_draft())
        self.assertIn("AGE_UNKNOWN", codes)
        self.assertIn("ALLERGIES_UNKNOWN", codes)
        # the patient leaves mid-consultation; nothing is lost and they can finish later
        state = self.session()["consultation"]
        self.assertEqual(list(self.session()["symptom_record"]["symptoms"]), ["headache"])
        returning = app.test_client()
        self.assertEqual(returning.get(f"/prescriptions/{'0' * 32}").status_code, 404)
        self.assertEqual(rx_store.prescriptions(), [])
        raw = self.complete(None)
        self.assertEqual(self.session()["consultation"]["stage"] != state["stage"], True)
        self.draft_from_card(raw)

    def test_G_session_expiration(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        page = self.doctor.get(f"/clinician/prescriptions/{rx['id']}").get_data(as_text=True)
        with self.doctor.session_transaction() as sess:
            sess["clinician_auth_at"] = time.time() - clinician_auth.SESSION_MAX_AGE_SECONDS - 5
        response = self.doctor.post(f"/clinician/prescriptions/{rx['id']}/authorize",
                                    data={"csrf": self.csrf_of(page), "password": PASSWORD, "attest": "yes",
                                          "content_hash": rx["content_hash"]})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(rx_store.prescription(rx["id"])["status"], rx_store.STATUS_PENDING)
        self.assertEqual(self.doctor.get("/clinician/").status_code, 302)
        # a patient whose session cookie is gone can no longer open the draft
        stranger = app.test_client()
        self.assertEqual(stranger.get(f"/prescriptions/{rx['id']}").status_code, 404)
        self.assertEqual(stranger.get(f"/prescriptions/{rx['id']}/draft.pdf").status_code, 404)

    def test_G_unauthorized_access(self):
        self.clinician_ready("adult_headache")
        rx = self.draft_from_card(self.complete())
        anonymous = app.test_client()
        self.assertEqual(anonymous.get("/clinician/").status_code, 302)
        self.assertEqual(anonymous.get("/clinician/protocols").status_code, 302)
        self.assertEqual(anonymous.post("/clinician/protocols/adult_headache/approve").status_code, 401)
        self.assertEqual(anonymous.get(f"/prescriptions/{rx['id']}/authorized.pdf").status_code, 404)
        self.assertEqual(self.request_draft("forged-token").status_code, 400)

    def test_G_login_lockout_and_unknown_user(self):
        self.make_clinician()
        client = app.test_client()
        for _ in range(clinician_auth.MAX_FAILED_LOGINS):
            self.assertEqual(self.login(client, password="wrong-password-123").status_code, 401)
        response = self.login(client)                      # correct password, but locked
        self.assertEqual(response.status_code, 401)
        self.assertIn("temporarily locked", response.get_data(as_text=True))
        self.assertEqual(self.login(client, username="nobody").status_code, 401)

    def test_G_portal_refuses_development_secret_key(self):
        app.config["TESTING"] = False
        app.secret_key = "dev-secret-key-change-me"
        try:
            response = app.test_client().get("/clinician/login")
        finally:
            app.config["TESTING"] = True
            app.secret_key = "test-secret"
        self.assertEqual(response.status_code, 503)


# ================================================================ E. pages served by the real app

class WebInterfaceTests(RxCase):
    def test_E_pages_render_for_patient_and_clinician(self):
        self.clinician_ready("adult_headache")
        raw = self.complete()
        self.assertIn("Send to a clinician for review", raw)
        rx = self.draft_from_card(raw)
        view = self.patient.get(f"/prescriptions/{rx['id']}").get_data(as_text=True)
        self.assertIn("Open draft document (PDF)", view)
        self.assertNotIn("Open authorized prescription", view)
        queue = self.doctor.get("/clinician/").get_data(as_text=True)
        self.assertIn(rx["id"][:8], queue)
        review = self.doctor.get(f"/clinician/prescriptions/{rx['id']}").get_data(as_text=True)
        for text in ("Authorize prescription", "Reject draft", "Create amended version", "Audit trail",
                     "TEST-ONLY-DOSE-P", "I have a headache since this morning"):
            self.assertIn(text, review)
        protocols = self.doctor.get("/clinician/protocols").get_data(as_text=True)
        self.assertIn("Approved", protocols)
        self.assertIn("Cannot produce prescription drafts.", protocols)      # other, unapproved protocols
        self.assertEqual(self.doctor.get("/clinician/login").status_code, 200)


if __name__ == "__main__":
    unittest.main()
