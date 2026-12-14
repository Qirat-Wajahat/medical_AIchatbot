"""End-to-end tests for the adaptive consultation: question selection, warning-sign
state, conditional pregnancy questions, protocol requirements and the final report.

Every test drives the real /chat route with a Flask test client, as the browser does.
Groq is disabled, so the wording checked here is the app's own deterministic text.
"""

import json
import os
import re
import unittest
from unittest.mock import patch

from app_flask import app
from services import clinical_knowledge, groq_responder
from test_consultation import _DOSE, _plain
from test_prescription import RxCase

SORE_THROAT_SCRIPT = [
    "My throat hurts.",
    "Yes, it hurts when I swallow food.",
    "No, I don't have any other difficulty swallowing or breathing.",
    "It started two days ago.",
    "Staying the same.",
    "Moderate.",
    "No, I don't have a cough.",
    "No, those are all the symptoms.",
    "I haven't taken any medicine.",
    "My allergies are unknown.",
]


class _Case(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"})
        self._env.start()
        groq_responder.guard.reset()
        clinical_knowledge.reload()
        import app_flask
        app_flask._AI_RESULTS.clear()   # Groq results cached per input must not leak between tests
        self.client = app.test_client()
        self.raw: list[str] = []
        self.cookies: list[int] = []

    def tearDown(self):
        self._env.stop()
        clinical_knowledge.reload()

    def say(self, message: str) -> str:
        response = self.client.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        self.cookies.extend(len(h) for h in response.headers.getlist("Set-Cookie"))
        raw = response.get_json()["messages"][-1]["text"]
        self.raw.append(raw)
        return _plain(raw)

    def run_script(self, messages) -> list[str]:
        return [self.say(message) for message in messages]

    def session(self) -> dict:
        with self.client.session_transaction() as sess:
            return json.loads(json.dumps(dict(sess)))

    def cons(self) -> dict:
        return self.session().get("consultation") or {}

    def warnings(self) -> dict:
        return {cid: entry["s"] for cid, entry in (self.cons().get("warnings") or {}).items()}

    def symptoms(self) -> dict:
        return (self.session().get("symptom_record") or {}).get("symptoms", {})

    @staticmethod
    def questions(replies) -> list[str]:
        out = []
        for reply in replies:
            found = re.findall(r"[^.!?]*\?", reply)
            if found:
                out.append(found[-1].strip())
        return out


# ------------------------------------------------------------------ the reported conversation

class ReportedSoreThroatConversation(_Case):
    def setUp(self):
        super().setUp()
        self.replies = self.run_script(SORE_THROAT_SCRIPT)

    def test_01_difficulty_swallowing_is_asked_on_its_own(self):
        first = self.replies[0]
        self.assertIn("difficulty swallowing", first)
        self.assertIn("rather than just pain when you swallow", first)
        self.assertNotIn("breathing", first)          # no combined swallowing-or-breathing question

    def test_02_painful_swallowing_is_not_treated_as_an_emergency(self):
        second = self.replies[1]
        self.assertEqual(self.symptoms()["painful swallowing"]["status"], "present")
        self.assertNotIn("emergency", second.lower())
        self.assertNotIn("urgent", second.lower())
        self.assertIn("different from difficulty swallowing", second)
        self.assertIn("only painful", second)          # one clarification, not escalation

    def test_03_clarified_no_rules_out_both_signs(self):
        third = self.replies[2]
        self.assertIn("swallowing is painful, but you are not having difficulty swallowing", third)
        self.assertIn("not having trouble breathing", third)
        self.assertEqual(self.warnings(), {"difficulty_swallowing": "not_present",
                                           "difficulty_breathing": "not_present"})

    def test_04_onset_progression_and_severity_are_recorded(self):
        throat = self.symptoms()["throat discomfort"]
        self.assertEqual(throat["onset"], "two days ago")
        self.assertEqual(throat["progression"], "same")
        self.assertEqual(throat["severity"], "moderate")

    def test_05_no_other_symptoms_marks_the_feature_screen_as_denied(self):
        for key in ("fever", "cough", "runny nose", "swollen glands"):
            self.assertEqual(self.symptoms()[key]["status"], "denied", key)
        self.assertNotIn("Do you have a cough?", " ".join(self.replies))

    def test_06_no_question_is_asked_twice_except_once_when_interrupted(self):
        asked = self.questions(self.replies)
        repeats = [q for q in set(asked) if asked.count(q) > 1]
        for question in repeats:
            self.assertEqual(asked.count(question), 2)
        self.assertIn("I've noted that you don't have cough", self.replies[6])
        self.assertIn("Coming back to my earlier question", self.replies[6])

    def test_07_only_material_questions_are_asked(self):
        asked = " | ".join(self.questions(self.replies)).lower()
        for unneeded in ("full name", "how old", "pregnan", "breastfeed", "long-term medical", "regularly"):
            self.assertNotIn(unneeded, asked)
        self.assertLessEqual(len(self.questions(self.replies)), 10)

    def test_08_every_question_has_a_recorded_reason(self):
        qlog = self.cons().get("qlog") or []
        self.assertTrue(qlog)
        for qid, tier in qlog:
            self.assertIn(tier.split(":")[0], ("safety", "assessment", "medicine_safety", "protocol"), qid)

    def test_09_no_medicine_taken_is_recorded_as_none(self):
        profile = self.cons()["profile"]
        self.assertEqual(profile["illness_medicines"]["status"], "none")
        self.assertIn("no medicine taken", self.replies[8])
        self.assertNotIn("cannot select a medicine", self.replies[8])

    def test_10_unknown_allergies_are_not_no_allergies(self):
        self.assertEqual(self.cons()["profile"]["allergies"]["status"], "not_sure")
        final = self.replies[-1]
        self.assertIn('has not been treated as "no allergies"', final)
        self.assertNotIn("no known allergies", final)

    def test_11_final_assessment_and_care_plan(self):
        final = self.replies[-1]
        self.assertIn("consult-card", self.raw[-1])
        self.assertIn("A viral throat infection", final)
        self.assertIn("A bacterial throat infection", final)
        self.assertIn("What fits", final)
        self.assertIn("What does not fit", final)
        self.assertIn("not a diagnosis", final)
        self.assertIn("Checked and not present", final)
        for section in ("Self-care", "Medicine information", "Safety checks",
                        "When to see a clinician", "Prescription"):
            self.assertIn(section, final)
        # care-plan hierarchy: medicines first, then the plan, warning signs, explanations; facts last
        self.assertLess(final.index("Medicine information"), final.index("Care plan"))
        self.assertLess(final.index("Care plan"), final.index("Possible explanations"))
        self.assertLess(final.index("Possible explanations"), final.index("About you"))
        self.assertIn("salty water", final)
        self.assertIn("For your symptoms, these non-prescription medicines may help", final)
        self.assertIn("Suggested option", final)
        self.assertIn("No prescription draft was prepared", final)
        self.assertIn("No qualified clinician has authorized", final)
        self.assertNotRegex(final, _DOSE)
        self.assertIn("consult-medicine-card", self.raw[-1])
        # the real product photo, linked to its product page, with the generic name
        self.assertIn('<img src="/product-image/', self.raw[-1])
        self.assertIn('href="https://www.dvago.pk/p/', self.raw[-1])
        self.assertIn("Calpol tablets", final)
        self.assertIn("not a brand recommendation", final)
        self.assertIn("Sources", final)
        self.assertIn("not been reviewed by a clinician", final)
        self.assertNotIn('<table class="consult-table">', self.raw[-1])

    def test_12_session_cookie_stays_small(self):
        self.assertTrue(self.cookies)
        self.assertLess(max(self.cookies), 4000)


# ------------------------------------------------------------------ pregnancy relevance

class PregnancyRelevanceTests(_Case):
    ABDO_ANSWERS = ["No", "Moderate", "No", "Same", "No", "No", "No", "No"]

    def asked(self, opening):
        replies = self.run_script([opening] + self.ABDO_ANSWERS)
        return " | ".join(self.questions(replies)).lower(), replies

    def test_male_patient_is_never_asked_about_pregnancy(self):
        asked, _ = self.asked("I'm a 40 year old man and I have stomach pain since yesterday")
        self.assertNotIn("pregnan", asked)
        self.assertEqual(self.cons()["profile"]["sex"], "male")

    def test_woman_for_whom_pregnancy_is_not_possible_is_not_asked(self):
        asked, _ = self.asked("I'm a 55 year old woman, I've been through the menopause. "
                              "I have lower abdominal pain since this morning")
        self.assertNotIn("pregnan", asked)
        self.assertEqual(self.cons()["profile"]["pregnancy"], "not_possible")
        self.assertNotIn("where is the pain", asked)     # "lower abdominal" already answered it

    def test_unknown_pregnancy_is_asked_with_a_reason_and_kept_unknown(self):
        reply = self.say("I'm a woman and I have lower tummy pain since yesterday")
        asked_pregnancy = False
        for _ in range(12):
            question = self.questions([reply])
            if not question:
                break
            current = question[-1].lower()
            if "pregnant" in current:
                self.assertIn("I ask because", reply)
                reply = self.say("I'm not sure")
                asked_pregnancy = True
                break
            if "getting better" in current:
                answer = "Staying the same."
            elif "mild, moderate" in current:
                answer = "Moderate."
            elif "other symptoms" in current:
                answer = "No other symptoms."
            elif "medicine for these symptoms" in current:
                answer = "I haven't taken any medicine."
            elif "allergies" in current:
                answer = "No known allergies."
            elif "long-term medical conditions" in current:
                answer = "No."
            else:
                answer = "No."
            reply = self.say(answer)
        self.assertTrue(asked_pregnancy, "pregnancy question was not asked")
        self.assertEqual(self.cons()["profile"]["pregnancy"], "not_sure")
        self.assertIn("treat pregnancy as possible", reply)

    def test_pregnancy_is_not_asked_for_a_sore_throat_without_a_protocol(self):
        replies = self.run_script(["I'm a 30 year old woman with a sore throat since yesterday",
                                   "No", "No", "No", "Same", "Mild", "No", "No"])
        self.assertNotIn("pregnan", " | ".join(self.questions(replies)).lower())

    def test_no_age_threshold_and_no_inference_from_gender_identity(self):
        self.say("I'm a 52 year old non-binary person and I have lower tummy pain since yesterday")
        profile = self.cons()["profile"]
        self.assertIsNone(profile["sex"])
        self.assertIsNone(profile["pregnancy"])          # unknown, not assumed either way


# ------------------------------------------------------------------ medicines and allergies

class MedicineSafetyTests(_Case):
    def test_existing_regular_medicine_is_used_in_the_safety_check(self):
        reply = self.say("I have a headache since this morning. I take warfarin every day.")
        for _ in range(18):
            if "consult-card" in self.raw[-1]:
                break
            questions = self.questions([reply])
            if not questions:
                break
            question = questions[-1].lower()
            if "getting better" in question:
                answer = "Staying the same."
            elif "mild, moderate" in question:
                answer = "Moderate."
            elif "medicine for these symptoms" in question:
                answer = "I haven't taken any medicine."
            elif "allergies" in question:
                answer = "No known allergies."
            elif "long-term medical conditions" in question or "medicines regularly" in question:
                answer = "No."
            elif "other symptoms" in question:
                answer = "No other symptoms."
            else:
                answer = "No."
            reply = self.say(answer)
        self.assertIn("warfarin", self.cons()["profile"]["regular_medicines"]["items"][0]["name"])
        final = reply
        self.assertIn("consult-card", self.raw[-1])
        self.assertRegex(final, r"Ibuprofen .*(?:warfarin|blood thinner)")
        # a medicine the patient already reported is not asked about again
        asked = " | ".join(question for raw in self.raw for question in self.questions([raw])).lower()
        self.assertNotIn("medicines regularly", asked)

    def test_known_allergy_excludes_that_medicine(self):
        reply = self.say("I have a sore throat since yesterday and I'm allergic to ibuprofen")
        for _ in range(18):
            if "consult-card" in self.raw[-1]:
                break
            questions = self.questions([reply])
            if not questions:
                break
            question = questions[-1].lower()
            if "getting better" in question:
                answer = "Staying the same."
            elif "mild, moderate" in question:
                answer = "Moderate."
            elif "medicine for these symptoms" in question:
                answer = "I haven't taken any medicine."
            elif "other symptoms" in question:
                answer = "No other symptoms."
            else:
                answer = "No."
            reply = self.say(answer)
        self.assertEqual(self.cons()["profile"]["allergies"]["items"], ["ibuprofen"])
        self.assertIn("allergy to ibuprofen", self.raw[0])
        asked = " | ".join(question for raw in self.raw for question in self.questions([raw])).lower()
        self.assertNotIn("allergies to medicines", asked)
        final = reply
        self.assertRegex(final, r"Ibuprofen .*Avoid .*allergy to ibuprofen")

    def test_i_dont_know_is_unknown_never_none(self):
        from services import patient_profile
        for field in ("allergies", "conditions", "regular_medicines", "illness_medicines"):
            for answer in ("I don't know", "no idea"):
                profile = patient_profile.new_profile()
                patient_profile.parse(answer.lower(), profile, {"kind": "profile", "field": field,
                                                                "id": "profile:" + field}, raw=answer)
                self.assertNotEqual(profile[field]["status"], "none", (field, answer))
        profile = patient_profile.new_profile()
        patient_profile.parse("i don't know", profile, {"kind": "profile", "field": "pregnancy_breastfeeding",
                                                        "id": "profile:pregnancy_breastfeeding"}, raw="I don't know")
        self.assertEqual(profile["pregnancy"], "not_sure")

    def test_i_dont_know_to_the_allergy_question_in_conversation(self):
        # headache that began this morning: no "better or worse" question; medicines and
        # allergies are asked together, and "no medicine" leaves allergies to ask on their own
        replies = self.run_script(["I have a headache since this morning", "No", "No", "Mild", "No",
                                   "No medicine", "I don't know"])
        self.assertEqual(self.cons()["profile"]["allergies"]["status"], "not_sure")
        self.assertNotIn("no known allergies", replies[-1])

    def test_unanswered_allergy_question_is_not_negative(self):
        self.run_script(["I have a sore throat since yesterday", "No", "No", "Same", "Mild", "No"])
        self.assertEqual(self.cons()["profile"]["allergies"]["status"], "unknown")


# ------------------------------------------------------------------ warning-sign state

class WarningStateTests(_Case):
    def test_negation_applies_across_a_comma_separated_warning_sign_list(self):
        # bleeding is screened once a fever with aches has lasted two days or more (dengue warning signs)
        self.say("I have a fever and body aches for three days")
        question = self.say("No, I don't have trouble breathing or chest pain.")
        self.assertIn("bleeding", question.lower())
        reply = self.say("No, I have no bleeding from my gums or nose, unusual bruising, or black stools.")
        self.assertNotIn("get medical care today", reply.lower())
        self.assertNotIn("severe dengue or another serious illness", reply.lower())
        self.assertFalse(any(status == "present" for status in self.warnings().values()))

    def test_patient_corrects_an_emergency_answer(self):
        self.say("I have a fever since yesterday")
        urgent = self.say("Yes")
        self.assertIn("emergency", urgent)
        reply = self.say("Sorry, I misunderstood. No, I don't have trouble breathing or chest pain.")
        self.assertIn("Thanks for correcting that", reply)
        self.assertEqual(reply.count("trouble breathing"), 2)    # one acknowledgement, one safety-net line
        self.assertNotIn("Just to be sure", reply)
        self.assertEqual(self.warnings()["difficulty_breathing"], "not_present")
        self.assertEqual(self.warnings()["chest_pain"], "not_present")
        self.assertTrue(self.cons()["corrections"])
        self.assertIn("temperature", reply)                        # the consultation continues safely

    def test_vague_reply_never_withdraws_an_emergency(self):
        self.say("I have a fever since yesterday")
        self.say("Yes")
        reply = self.say("I'm not sure")
        self.assertIn("emergency", reply.lower())
        self.assertTrue(any(s == "present" for s in self.warnings().values()))

    def test_genuine_emergency_stops_routine_questions(self):
        self.say("My throat is very sore since yesterday")
        replies = self.run_script(["Yes, I can't swallow my saliva and I'm drooling", "I'm not sure",
                                   "What should I take?"])
        for reply in replies:
            self.assertIn("emergency", reply.lower())
            self.assertNotIn("consult-card", self.raw[-1])
        self.assertNotIn("Nice to meet you", " ".join(replies))
        self.assertEqual(self.warnings()["difficulty_swallowing"], "present")

    def test_unclear_answer_is_clarified_once_then_kept_unclear(self):
        self.say("I have a sore throat since yesterday")
        clarify = self.say("I'm not sure")
        self.assertIn("only painful", clarify)
        reply = self.say("Maybe")
        self.assertIn("record it as unclear rather than ruling it out", reply)
        self.assertEqual(self.warnings()["difficulty_swallowing"], "unclear")
        final_replies = []
        for _ in range(16):
            if "consult-card" in self.raw[-1]:
                break
            questions = self.questions([reply])
            if not questions:
                break
            current = questions[-1].lower()
            if "getting better" in current:
                answer = "Staying the same."
            elif "mild, moderate" in current:
                answer = "Moderate."
            elif "other symptoms" in current:
                answer = "No other symptoms."
            elif "medicine for these symptoms" in current:
                answer = "I haven't taken any medicine."
            elif "allergies" in current:
                answer = "I don't know."
            else:
                answer = "No."
            reply = self.say(answer)
            final_replies.append(reply)
        final = " ".join(final_replies)
        self.assertIn("Could not be confirmed or ruled out", final)

    def test_a_new_symptom_is_not_a_yes_to_a_warning_question(self):
        self.say("I have a fever since yesterday")
        reply = self.say("I have a bad cough")
        self.assertNotIn("emergency", reply.lower())
        self.assertNotIn("difficulty_breathing", [c for c, s in self.warnings().items() if s == "present"])

    def test_bare_ok_to_a_warning_question_is_not_skipped(self):
        self.say("I have a sore throat since yesterday")
        reply = self.say("ok")
        self.assertIn("only painful", reply)


class AdaptiveSelectionIntegrationTests(_Case):
    def test_application_uses_a_model_choice_from_the_full_candidate_set(self):
        first = {"id": "finding:temperature", "kind": "finding", "finding": "temperature",
                 "symptoms": [], "text": "Have you measured your temperature?",
                 "reason": {"tier": "assessment", "affects": ["assessment"]}, "required": False}
        second = {"id": "finding:hydration", "kind": "finding", "finding": "hydration",
                  "symptoms": [], "text": "Are you able to drink fluids normally?",
                  "reason": {"tier": "assessment", "affects": ["assessment"]}, "required": False}
        with patch("services.consultation.question_candidates", return_value=[first, second]):
            with patch("services.ai_reasoning.propose_next_question", return_value={
                "provider": "groq", "status": "validated", "decision": "ask",
                "selected_question": second,
            }) as propose:
                reply = self.say("I have a fever since yesterday")
        self.assertIn(second["text"], reply)
        self.assertEqual(len(propose.call_args.kwargs["deterministic_candidates"]), 2)
        self.assertEqual(self.session()["symptom_record"]["pending"]["id"], second["id"])


# ------------------------------------------------------------------ straightforward complaint

class StraightforwardComplaintTests(_Case):
    def test_blocked_nose_gets_advice_without_prescription_preparation(self):
        replies = self.run_script(["I have a blocked nose and sneezing since two days", "No", "Same",
                                   "No"])
        asked = " | ".join(self.questions(replies)).lower()
        self.assertNotIn("when did", asked)              # "since two days" already answered it
        for unneeded in ("full name", "how old", "pregnan", "long-term medical"):
            self.assertNotIn(unneeded, asked)
        final = replies[-1]
        self.assertIn("consult-card", self.raw[-1])
        self.assertIn("Self-care", final)
        self.assertIn("No prescription draft was prepared", final)
        self.assertNotIn("rx-request", self.raw[-1])
        self.assertNotRegex(final, _DOSE)


# ------------------------------------------------------------------ protocol requirements

class ProtocolRequirementTests(RxCase):
    """With a clinician-approved protocol, its own requirements are asked, and only then."""

    def test_requirements_are_asked_only_when_a_protocol_is_approved(self):
        self.clinician_ready("adult_headache")
        raw = self.complete(opening="I'm a 40 year old man with a headache since this morning")
        asked = " | ".join(self.questions).lower()
        self.assertIn("medicines regularly", asked)
        self.assertIn("long-term medical conditions", asked)
        self.assertIn("full name", asked)
        self.assertNotIn("how old", asked)               # volunteered
        self.assertNotIn("pregnan", asked)               # not possible for this patient
        lead = [r for r in self.raw if "clinician-approved treatment protocol may apply" in r]
        self.assertEqual(len(lead), 1)
        self.assertIn("PENDING CLINICIAN REVIEW — NOT AN AUTHORIZED PRESCRIPTION", _plain(raw))

    def test_without_approval_the_same_complaint_needs_no_protocol_questions(self):
        raw = self.complete(opening="I'm a 40 year old man with a headache since this morning")
        asked = " | ".join(self.questions).lower()
        for unneeded in ("full name", "medicines regularly", "long-term medical conditions"):
            self.assertNotIn(unneeded, asked)
        plain = _plain(raw)
        self.assertIn("No qualified clinician has authorized", plain)
        self.assertNotIn("rx-request", raw)


if __name__ == "__main__":
    unittest.main()
