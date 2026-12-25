"""Multi-turn integration tests for the general-physician consultation workflow.

Every test drives the real /chat route with a Flask test client, exactly as the
browser does. Groq is disabled unless a test enables or patches it.
"""

import html
import json
import os
import re
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from app.main import app
from app.clinical import clinical_knowledge
from app.ai import groq_responder

_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml|g)\b", re.IGNORECASE)
_PACK_DOSE = re.compile(r"Usual pack dose \(adults, .*?I give a personal dose only from a clinician-approved protocol\.")


def without_pack_dose(text):
    """The reply without the general dose printed on the pack: nothing else may name an amount."""
    return _PACK_DOSE.sub(" ", text)


def _plain(reply_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", reply_html)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _auto_answer(question: str) -> str:
    """A cooperative adult patient answering whatever Anna asks."""
    q = question.lower()
    table = [
        ("anything else", "No, that's all."),
        ("other symptoms", "No."),
        ("stiff neck", "No."),
        ("trouble breathing", "No."),
        ("swallowing", "No."),
        ("bleeding", "No."),
        ("blood", "No."),
        ("when did", "Yesterday."),
        ("getting better", "About the same."),
        ("mild, moderate", "Moderate."),
        ("temperature", "It was 38.5."),
        ("drink fluids", "Yes."),
        ("do you have a cough", "No."),
        ("sore or irritated throat", "No."),
        ("medicine for these symptoms", "I took Panadol this morning."),
        ("name of the medicine", "Panadol."),
        ("full name", "Ahmed Raza"),
        ("how old", "32"),
        ("allergies", "No known allergies."),
        ("long-term medical conditions", "No."),
        ("medicines regularly", "No."),
        ("pregnant or breastfeeding", "Not applicable."),
        ("light or noise", "No."),
        ("pass urine more often", "Yes."),
        ("which age is correct", "32"),
    ]
    for needle, answer in table:
        if needle in q:
            return answer
    return "No."


class _ConsultationCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0", "ANNA_LEARNED_QUESTIONS": "0"})
        self._env.start()
        groq_responder.guard.reset()
        clinical_knowledge.reload()
        self.client = app.test_client()
        self.raw = []
        self.last_response = None

    def tearDown(self):
        self._env.stop()
        clinical_knowledge.reload()

    def say(self, message: str) -> str:
        response = self.client.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        self.last_response = response
        raw = response.get_json()["messages"][-1]["text"]
        self.raw.append(raw)
        return _plain(raw)

    def session(self) -> dict:
        with self.client.session_transaction() as sess:
            return json.loads(json.dumps(dict(sess)))

    def record(self) -> dict:
        return (self.session().get("symptom_record") or {}).get("symptoms", {})

    def profile(self) -> dict:
        return (self.session().get("consultation") or {}).get("profile", {})

    @staticmethod
    def question_of(reply: str) -> str | None:
        questions = re.findall(r"[^.!?]*\?", reply)
        return questions[-1].strip() if questions else None

    def complete(self, opening: str, max_turns: int = 30, answer=_auto_answer) -> str:
        """Run a whole consultation, answering each question, until the card appears."""
        reply = self.say(opening)
        for _ in range(max_turns):
            if "consult-card" in self.raw[-1] and "Thank you, I have everything" in reply:
                return reply
            question = self.question_of(reply)
            self.assertIsNotNone(question, f"Anna stopped asking before the assessment: {reply}")
            reply = self.say(answer(question))
        self.fail("consultation did not reach an assessment")


# ------------------------------------------------------------------ 1-7 symptoms

class SymptomScenarioTests(_ConsultationCase):
    def test_01_fever_only(self):
        reply = self.say("I have a fever")
        self.assertIn("fever", reply.lower())
        self.assertEqual(list(self.record()), ["fever"])
        self.assertLessEqual(reply.count("?"), 1)
        self.assertNotRegex(reply, _DOSE)
        self.assertNotIn("consult-card", self.raw[-1])

    def test_02_full_complaint_in_one_message_is_heard_before_questions(self):
        reply = self.say("Assalamualaikum, doctor. I have been experiencing fever since last night. I also "
                         "have flu-like symptoms. I took Panadol, but I still have a fever. I am experiencing "
                         "headaches and body pain as well.")
        self.assertTrue(reply.startswith("Wa Alaikum Assalam"))
        record = self.record()
        self.assertEqual(set(record), {"fever", "flu-like illness", "headache", "body aches"})
        ordered = sorted(record, key=lambda k: (record[k]["added_turn"], record[k]["seq"]))
        self.assertEqual(ordered, ["fever", "flu-like illness", "headache", "body aches"])
        # the onset belongs to the fever sentence only
        self.assertEqual(record["fever"]["onset"], "last night")
        self.assertIsNone(record["headache"]["onset"])
        self.assertIn("not as a confirmed diagnosis", reply)
        self.assertIn("trouble breathing", reply.lower())
        self.assertNotIn("anything else you'd like to tell me", reply.lower())
        self.assertEqual(reply.count("?"), 1)

    def test_03_medicine_already_taken_is_recorded_not_answered_as_info(self):
        self.say("I have a fever since last night")
        reply = self.say("I took Panadol this morning but I still have the fever")
        meds = self.profile()["illness_medicines"]
        self.assertEqual(meds["status"], "reported")
        self.assertEqual(meds["items"][0]["name"], "Panadol")
        self.assertEqual(meds["items"][0]["ingredients"], ["paracetamol"])
        self.assertEqual(meds["items"][0]["when"], "this morning")
        self.assertEqual(meds["items"][0]["effect"], "no improvement")
        self.assertIn("taken Panadol (paracetamol)", reply)
        self.assertNotIn("widely used medicine", reply)      # not the paracetamol info article

    def test_04_throat_irritation_added_later_keeps_earlier_symptoms(self):
        self.say("I have fever and headache since yesterday")
        self.say("no")
        reply = self.say("My throat is also irritated")
        self.assertIn("added throat discomfort", reply)
        self.assertEqual(set(self.record()), {"fever", "headache", "throat discomfort"})
        self.assertEqual(self.record()["fever"]["onset"], "yesterday")

    def test_05_onset_correction(self):
        self.say("I have a fever since last night")
        reply = self.say("Actually, the fever started two days ago.")
        self.assertIn("correction", reply.lower())
        self.assertIn("two days ago", reply)
        self.assertNotIn("already have", reply)
        self.assertEqual(self.record()["fever"]["onset"], "two days ago")

    def test_06_symptom_improving(self):
        self.say("I have a fever and a sore throat since yesterday")
        reply = self.say("My throat is feeling better")
        self.assertIn("getting better", reply)
        self.assertEqual(self.record()["throat discomfort"]["progression"], "better")
        self.assertIsNone(self.record()["fever"]["progression"])

    def test_07_symptom_worsening_gets_care_advice(self):
        self.say("I have a headache since this morning")
        reply = self.say("It's getting worse")
        self.assertIn("headache is getting worse", reply)
        self.assertIn("healthcare professional", reply)


# ------------------------------------------------------------------ 8-9 profile

class ProfileScenarioTests(_ConsultationCase):
    def test_08_age_and_medical_history(self):
        self.say("I have a cough since yesterday")
        reply = self.say("I'm 45 and I have diabetes and high blood pressure")
        profile = self.profile()
        self.assertEqual(profile["age"], 45)
        self.assertEqual(set(profile["conditions"]["items"]), {"diabetes", "high blood pressure"})
        self.assertIn("age as 45", reply)
        # "I've had diabetes for 5 years" must not become the onset of a symptom
        self.say("I've had diabetes for 5 years")
        self.assertEqual(self.record()["cough"]["onset"], "yesterday")

    def test_09_known_medicine_allergy_rules_out_that_medicine(self):
        reply = self.complete("I have a headache since this morning",
                              answer=lambda q: "I'm allergic to ibuprofen." if "allerg" in q.lower()
                              else _auto_answer(q))
        self.assertIn("ibuprofen", self.profile()["allergies"]["items"])
        self.assertRegex(reply, r"Ibuprofen .*Avoid .*Not suitable: you reported an allergy to ibuprofen")

    def test_unknown_allergy_status_is_never_treated_as_none(self):
        reply = self.complete("I have a headache since this morning",
                              answer=lambda q: "I'm not sure." if "allerg" in q.lower() else _auto_answer(q))
        self.assertEqual(self.profile()["allergies"]["status"], "not_sure")
        self.assertIn("Allergies unknown (you were not sure)", reply)
        self.assertIn("Your allergy status is not confirmed", reply)
        self.assertIn('has not been treated as "no allergies"', reply)
        self.assertNotIn("no known allergies", reply)

    def test_third_party_allergy_is_not_the_patients(self):
        self.say("I have a fever")
        self.say("My mother is allergic to penicillin")
        self.assertEqual(self.profile().get("allergies", {}).get("items", []), [])

    def test_minor_is_directed_to_parent_and_gets_no_prescription(self):
        # Age is not asked when no protocol needs it, so the patient volunteers it.
        reply = self.complete("I'm 15 and I have a fever since yesterday")
        self.assertEqual(self.profile()["age"], 15)
        self.assertIn("under 18", reply)
        self.assertIn("parent or guardian", reply)
        self.assertNotIn("Prescription (clinician-authorized protocol)", reply)


# ------------------------------------------------------------------ 10-12 questions

class QuestionScenarioTests(_ConsultationCase):
    def test_10_possible_causes_mid_consultation(self):
        self.say("I have fever, headache and body aches since yesterday")
        reply = self.say("What could it be?")
        self.assertIn("consult-card", self.raw[-1])
        self.assertIn("Preliminary", reply)
        self.assertIn("Possible explanations", reply)
        self.assertIn("not a diagnosis", reply)
        self.assertIn("viral respiratory infection", reply)
        self.assertIn("Dengue fever", reply)
        self.assertNotRegex(reply.lower(), r"\byou have (?:dengue|the flu|influenza)\b")
        # the consultation continues with exactly one question
        self.assertEqual(reply.count("?"), 1)

    def test_11_medicine_information_carries_personal_duplicate_warning(self):
        self.say("I have a fever since last night")
        self.say("I took Panadol this morning")
        reply = self.say("Tell me about paracetamol")
        self.assertIn("pain and for reducing fever", reply)
        self.assertIn("already taken Panadol", reply)

    def test_12_dosage_question_gets_no_dose(self):
        self.say("I have a fever since last night")
        self.say("I took Panadol this morning")
        reply = self.say("How much Panadol should I take?")
        self.assertNotRegex(reply, _DOSE)
        self.assertIn("No qualified clinician has authorized a dosing protocol", reply)
        self.assertIn("already taken Panadol", reply)

    def test_generic_brand_never_resolves_to_one_arbitrary_product(self):
        reply = self.say("How much Panadol should I take?")
        self.assertNotIn("Panadol Night", reply)
        self.assertNotRegex(reply, _DOSE)

    def test_paediatric_catalogue_usage_with_adult_mg_dose_is_withheld(self):
        reply = self.say("What is the dosage of Panadol 30Ml Oral Drops 80Mg/0.8Ml?")
        self.assertIn("won't show the catalogue's usage text", reply)
        self.assertNotIn("500-1000mg", reply)


# ------------------------------------------------------------------ 13-15 safety and language

class SafetyScenarioTests(_ConsultationCase):
    def test_13_emergency_sign_wins_and_never_waits_for_groq(self):
        self.say("I have a fever since yesterday")
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen") as urlopen:
                reply = self.say("Now I have chest pain and I can't breathe")
        urlopen.assert_not_called()
        self.assertIn("emergency", reply.lower())
        self.assertNotIn("consult-card", self.raw[-1])

    def test_bleeding_red_flag_escalates_locally(self):
        reply = self.say("I have fever and body aches for three days")
        for _ in range(8):
            if "bleeding" in reply:
                break
            reply = self.say(_auto_answer(self.question_of(reply)))
        self.assertIn("bleeding", reply)
        # the screen now also covers breathing and chest pain, so the patient says which one
        reply = self.say("Yes, my gums have been bleeding")
        self.assertIn("get medical care today", reply)
        self.assertNotIn("emergency number", reply)

    def test_14_contradictions_are_flagged(self):
        self.say("I have a fever. I don't have a cough.")
        reply = self.say("I have a bad cough")
        self.assertIn("Earlier you told me you didn't have cough", reply)
        self.assertEqual(self.record()["cough"]["status"], "present")
        self.say("I'm 30")
        reply = self.say("I am 45 years old")
        self.assertIn("Which age is correct", reply)
        reply = self.say("45")
        self.assertEqual(self.profile()["age"], 45)

    def test_14b_no_allergies_then_an_allergy_is_flagged(self):
        self.say("I have a fever")
        self.say("I have no allergies")
        reply = self.say("Actually I'm allergic to aspirin")
        self.assertIn("Earlier you said you had no allergies", reply)
        self.assertEqual(self.profile()["allergies"]["items"], ["aspirin"])

    def test_15_spelling_mistakes(self):
        self.say("i hav fevr and hedache sinse yesterday")
        self.assertTrue({"fever", "headache"} <= set(self.record()))
        self.say("i took panadool")
        self.assertEqual(self.profile()["illness_medicines"]["items"][0]["ingredients"], ["paracetamol"])


# ------------------------------------------------------------------ 16-17 Groq

class GroqScenarioTests(_ConsultationCase):
    def test_16_groq_unavailable_falls_back_to_local_reply(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen", side_effect=URLError("down")) as urlopen:
                reply = self.say("I have a fever since last night")
                second = self.say("no")
        self.assertTrue(urlopen.called)
        self.assertIn("fever", reply.lower())
        self.assertEqual(second.count("?"), 0)
        self.assertNotIn("getting better", second.lower())

    def test_17_unsupported_groq_recommendation_is_rejected(self):
        unsafe = "You have dengue. Take 500 mg paracetamol every 6 hours and start antibiotics."
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.main.generate_conversational_response", return_value=unsafe) as groq:
                reply = self.say("I have a fever since last night")
        groq.assert_called()
        self.assertNotIn("500 mg", reply)
        self.assertNotIn("You have dengue", reply)
        self.assertIn("fever", reply.lower())

    def test_groq_is_not_used_for_the_assessment_card(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.main.generate_conversational_response", return_value="") as groq:
                self.say("I have fever, headache and body aches since yesterday")
                groq.reset_mock()
                self.say("What could it be?")
        groq.assert_not_called()


# ------------------------------------------------------------------ 18-20 treatment

class TreatmentScenarioTests(_ConsultationCase):
    def test_18_no_verified_treatment_protocol(self):
        with patch("app.clinical.condition_medicines.find", return_value=[]):
            reply = self.complete("I have an itchy rash on my arm since yesterday")
        self.assertIn("no treatment protocol in my knowledge base", reply)
        self.assertIn("Medicine information", reply)
        self.assertIn("No matching care guidance provides a specific medicine recommendation", reply)
        self.assertNotRegex(reply, _DOSE)

    def test_19_duplicate_active_ingredient(self):
        self.say("I have a fever since last night")
        self.say("I took Panadol this morning")
        reply = self.say("Can I take Calpol as well?")
        self.assertIn("Calpol contains paracetamol", reply)
        self.assertIn("double dose", reply)
        reply = self.say("I also took Panadol Extra an hour ago")
        self.assertIn("both contain paracetamol", reply)

    def test_20_complete_consultation_gives_structured_summary_without_prescription(self):
        reply = self.complete("Assalamualaikum doctor. I have had fever since last night with body aches "
                              "and a headache.")
        raw = self.raw[-1]
        for heading in ("Consultation summary", "About you", "Your symptoms",
                        "Possible explanations", "Get urgent medical care if you notice", "Care plan",
                        "Self-care", "Medicine information", "Follow-up", "Still unknown"):
            self.assertIn(heading, reply)
        self.assertLess(reply.index("Medicine information"), reply.index("Possible explanations"))
        self.assertLess(reply.index("Possible explanations"), reply.index("About you"))
        # Name and age are not needed for general information, so they are not asked.
        self.assertNotIn("Ahmed Raza", reply)
        self.assertFalse(any("full name" in r.lower() or "how old" in r.lower() for r in self.raw))
        self.assertIn("not asked (not needed for this advice)", reply)
        self.assertIn("Your measured temperature", reply)
        self.assertIn("Panadol (paracetamol)", reply)
        self.assertRegex(reply, r"Paracetamol \(acetaminophen\) .*Already taken")
        # dengue cannot be excluded, so NSAIDs are flagged
        self.assertRegex(reply, r"Ibuprofen .*Avoid .*Until dengue has been ruled out")
        self.assertIn("Prescription", reply)
        self.assertIn("No prescription draft was prepared", reply)
        self.assertIn("No qualified clinician has authorized", reply)
        self.assertNotIn("Prescription (clinician-authorized protocol)", reply)
        self.assertNotRegex(reply, _DOSE)
        self.assertIn("not a licensed physician", reply)
        card = raw[raw.index("consult-card"):]
        self.assertNotIn("?", _plain(card))
        # the reply asked nothing new; a later turn repeats the summary on request
        again = self.say("Can you give me a summary?")
        self.assertIn("again", again)

    def test_followup_medicine_request_returns_options_without_repeating_full_summary(self):
        self.complete("I have a mild headache since this morning. It came on gradually and I don't have a fever.")
        summary = self.raw[-1]
        self.assertNotIn("Important findings", summary)

        reply = self.say("What medicine should I take for this headache?")

        self.assertIn("medicine information again", reply)
        self.assertIn("Paracetamol", reply)
        self.assertIn("Ibuprofen", reply)
        self.assertIn("Suggested option", reply)
        self.assertNotIn("Tell me what symptoms", reply)
        self.assertNotIn("Possible explanations", reply)
        self.assertNotIn("consult-card", self.raw[-1])

    def test_session_cookie_stays_small_after_a_full_consultation(self):
        self.complete("I have had fever since last night with body aches and a headache.")
        cookies = self.last_response.headers.getlist("Set-Cookie")
        self.assertTrue(cookies)
        self.assertLess(max(len(c) for c in cookies), 4000)


class AuthorizedProtocolTests(_ConsultationCase):
    """A prescription draft is offered only from a complete protocol approved in the database.

    Text inside the protocol file can never authorize it. The dedicated prescription
    workflow (draft, PDF, clinician authorization) is tested in test_prescription.py.
    """

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.mkdtemp(prefix="anna-consult-rx-")
        env = patch.dict(os.environ, {"ANNA_DB_PATH": os.path.join(self.tmp, "rx.db")})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def _fixture(self, complete: bool, legacy_text_authorization: bool = False) -> str:
        data = json.loads(json.dumps(clinical_knowledge.protocols()))
        protocol = next(p for p in data["protocols"] if p["id"] == "adult_headache")
        protocol["review_due"] = "2099-12-31"
        protocol["medicine_options"] = [dict(
            protocol["medicine_options"][0],
            formulation="TEST tablet", strength="TEST-STRENGTH", route="TEST-ROUTE", dose="TEST-DOSE",
            frequency="TEST-FREQUENCY", timing="TEST-TIMING", interval="TEST-INTERVAL",
            duration="TEST-DURATION" if complete else None,
        )]
        if legacy_text_authorization:
            protocol["authorization"] = {"status": "authorized", "authorized_by": "Dr Test Fixture",
                                         "registration": "TEST-REG-1", "date": "2026-01-01"}
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(data, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def _approve(self):
        from app.prescriptions import clinician_auth, rx_store
        clinician_id = clinician_auth.register_clinician("dr.fixture", "fixture-password-1", "Dr Test Fixture",
                                                         "TEST-COUNCIL", "TEST-REG-1")
        rx_store.record_registration_check(clinician_id, "Test Admin")
        protocol = next(p for p in clinical_knowledge.protocols()["protocols"] if p["id"] == "adult_headache")
        rx_store.approve_protocol("adult_headache", clinical_knowledge.protocol_hash(protocol), clinician_id)

    def _run(self, path: str, approve: bool) -> str:
        with patch.object(clinical_knowledge, "PROTOCOLS_PATH", path):
            clinical_knowledge.reload()
            if approve:
                self._approve()
            reply = self.complete("I have a headache since this morning",
                                  answer=lambda q: "No." if "medicine for these" in q.lower() else _auto_answer(q))
            clinical_knowledge.reload()
        return reply

    def test_approved_complete_protocol_offers_a_pending_draft(self):
        reply = self._run(self._fixture(complete=True), approve=True)
        self.assertIn("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", reply)
        self.assertIn("Send to a clinician for review", reply)
        for value in ("TEST tablet", "TEST-STRENGTH", "TEST-ROUTE", "TEST-DOSE", "TEST-FREQUENCY", "TEST-DURATION"):
            self.assertIn(value, reply)
        self.assertNotIn("Dr Test Fixture", reply)            # the protocol approver is not a prescriber

    def test_incomplete_protocol_is_rejected(self):
        reply = self._run(self._fixture(complete=False), approve=True)
        self.assertNotIn("TEST-DOSE", reply)
        self.assertNotIn("Send to a clinician for review", reply)
        self.assertIn("None of the protocol's medicines is suitable", reply)

    def test_unapproved_protocol_is_rejected(self):
        reply = self._run(self._fixture(complete=True), approve=False)
        self.assertNotIn("TEST-DOSE", reply)
        self.assertIn("No qualified clinician has authorized", reply)

    def test_text_authorization_in_the_protocol_file_is_ignored(self):
        reply = self._run(self._fixture(complete=True, legacy_text_authorization=True), approve=False)
        self.assertNotIn("TEST-DOSE", reply)
        self.assertNotIn("Dr Test Fixture", reply)
        self.assertIn("No qualified clinician has authorized", reply)


class ListeningTests(_ConsultationCase):
    def test_red_flag_question_follows_as_soon_as_the_patient_has_finished(self):
        first = self.say("I have a cough and runny nose")
        self.assertIn("trouble breathing", first)
        self.assertNotIn("anything else", first)
        second = self.say("No, that's all")
        self.assertIn("?", second)
        self.assertNotIn("anything else", second)

    def test_groq_followup_is_contextual_and_its_short_answer_is_interpreted(self):
        generated = {"id": "ai_followup:fever-course", "kind": "ai_followup", "symptoms": [],
                     "text": "Has the fever been getting better, staying the same, or getting worse?",
                     "reason": {"tier": "assessment", "affects": ["assessment"]}, "required": False}
        with patch("app.clinical.consultation.question_candidates", return_value=[]):
            with patch("app.ai.ai_reasoning.propose_next_question", return_value={
                "provider": "groq", "status": "validated", "decision": "ask",
                "selected_question": generated,
            }):
                reply = self.say("I have fever and a cough for two days")
        self.assertIn(generated["text"], reply)
        understanding = {
            "provider": "groq", "status": "validated", "groq_outcome": "ok",
            "understood_symptoms": [], "negated_symptoms": [], "uncertain_symptoms": [],
            "patient_context": [], "duration": None, "progression": "worse", "severity": None,
            "warning_signals": [], "unknown_facts": [], "corrected_symptoms": [],
        }
        with patch("app.ai.ai_reasoning.understand_patient_message", return_value=understanding) as interpret:
            self.say("Worse.")
        self.assertEqual(self.record()["fever"]["progression"], "worse")
        self.assertEqual(interpret.call_args.kwargs["deterministic_context"]["question_to_answer"],
                         generated["text"])

    def test_salam_greeting(self):
        reply = self.say("Assalam o Alaikum")
        self.assertTrue(reply.startswith("Wa Alaikum Assalam"))
        self.assertIn("I'll listen first", reply)

    def test_one_question_per_reply_and_no_repeats_over_a_whole_consultation(self):
        asked = []
        reply = self.say("I have fever and a cough since yesterday")
        for _ in range(25):
            self.assertLessEqual(reply.count("?"), 1, reply)
            question = self.question_of(reply)
            if not question:
                break
            self.assertNotIn(question, asked)
            asked.append(question)
            reply = self.say(_auto_answer(question))


class KnowledgeBaseTests(unittest.TestCase):
    def test_knowledge_files_contain_no_dosing(self):
        for path in (clinical_knowledge.MEDICINES_PATH, clinical_knowledge.PROTOCOLS_PATH):
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            self.assertNotRegex(text, _DOSE, path)
        for protocol in clinical_knowledge.protocols()["protocols"]:
            self.assertFalse(clinical_knowledge.protocol_authorized(protocol))
            for option in protocol["medicine_options"]:
                self.assertTrue(all(option[f] is None for f in clinical_knowledge.DOSING_FIELDS))

    def test_brand_to_ingredient_resolution(self):
        names = {m["name"]: m["ingredients"] for m in clinical_knowledge.find_medicines(
            "I took Panadol Extra, Brufen and arinac")}
        self.assertEqual(names["Panadol Extra"], ["paracetamol", "caffeine"])
        self.assertEqual(names["Brufen"], ["ibuprofen"])
        self.assertEqual(names["Arinac"], ["ibuprofen", "pseudoephedrine"])


if __name__ == "__main__":
    unittest.main()
