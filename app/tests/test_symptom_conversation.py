"""Multi-turn regression tests for symptom memory, context, medicine limits and reply quality.

Every test drives the real /chat route with a test client, exactly as the
browser does. Groq is disabled unless a test patches it, so replies are the
application's own deterministic output.
"""

import html
import os
import re
import unittest
from unittest.mock import patch

from app.main import app, medicine_retriever
from app.ai import groq_responder


def _plain(reply_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", reply_html)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


class _ConversationCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"})
        self._env.start()
        groq_responder.guard.reset()
        self.client = app.test_client()
        self.replies = []

    def tearDown(self):
        self._env.stop()

    def say(self, message: str) -> str:
        response = self.client.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        raw = response.get_json()["messages"][-1]["text"]
        self.replies.append(raw)
        return _plain(raw)

    def record(self) -> dict:
        with self.client.session_transaction() as sess:
            return (sess.get("symptom_record") or {}).get("symptoms", {})

    @staticmethod
    def question_of(reply: str) -> str | None:
        questions = re.findall(r"[^.!?]*\?", reply)
        return questions[-1].strip() if questions else None


class OriginalReportedConversationTests(_ConversationCase):
    """The exact conversation from the bug report."""

    def test_reported_conversation_keeps_every_symptom_and_never_shows_products(self):
        with patch.object(medicine_retriever, "retrieve") as retrieve:
            first = self.say("I had fever since last night.")
            second = self.say("I had flu also.")
            third = self.say("Still experiencing it.")
            fourth = self.say("Is getting worse. What medicines did it take?")
            fifth = self.say("I had abrasion in my throat since last night.")
            sixth = self.say("And also abrasion in my throat.")
        retrieve.assert_not_called()
        self.assertFalse(any("medicine-grid" in reply or "<img" in reply for reply in self.replies))

        self.assertIn("fever", first.lower())
        self.assertIn("last night", first)
        # "I had flu also" is an additional current symptom, not a past one.
        self.assertNotIn("you had", second.lower())
        self.assertIn("flu-like symptoms", second)
        self.assertIn("not as a confirmed diagnosis", second)
        self.assertIn("still there", third)
        # "getting worse" is understood as progression, not an article about influenza.
        self.assertIn("getting worse", fourth)
        self.assertNotIn("contagious viral infection", fourth)
        self.assertIn("safety checks", fourth)
        self.assertIn("pharmacist or doctor", fourth)
        # the throat symptom is added, with the user's own words
        self.assertIn("throat discomfort", fifth)
        self.assertIn("abrasion in my throat", fifth)
        self.assertNotIn("You’ve been experiencing fever and flu", fifth)
        # repeating it does not re-add it or repeat a stale summary
        self.assertIn("already have", sixth)
        self.assertNotIn("You’ve been experiencing", sixth)

        record = self.record()
        self.assertEqual(set(record), {"fever", "flu-like illness", "throat discomfort"})
        self.assertEqual(record["fever"]["onset"], "last night")
        self.assertEqual(record["fever"]["status"], "present")
        self.assertEqual(record["fever"]["progression"], "worse")
        self.assertTrue(record["flu-like illness"]["self_described"])
        self.assertEqual(record["flu-like illness"]["status"], "present")
        self.assertEqual(record["throat discomfort"]["onset"], "last night")
        self.assertEqual(record["throat discomfort"]["description"], "abrasion in my throat")
        self.assertEqual(record["throat discomfort"]["terms"], ["abrasion in my throat"])
        self.assertIsNone(record["fever"]["severity"])


class SymptomAccumulationTests(_ConversationCase):
    def test_fever_then_throat_discomfort(self):
        self.say("I have fever.")
        self.say("Last night.")
        reply = self.say("My throat is also hurting.")
        self.assertIn("added throat discomfort", reply)
        self.assertNotIn("When did your fever start", reply)
        record = self.record()
        self.assertEqual(record["fever"]["onset"], "last night")
        self.assertEqual(record["throat discomfort"]["status"], "present")

    def test_fever_then_cough(self):
        self.say("I have a fever since yesterday")
        reply = self.say("Now I also have a cough")
        self.assertIn("added cough", reply)
        self.assertEqual(set(self.record()), {"fever", "cough"})
        self.assertEqual(self.record()["fever"]["onset"], "yesterday")

    def test_multiple_symptoms_in_one_message(self):
        reply = self.say("I have a headache, a runny nose and I feel tired since this morning")
        record = self.record()
        self.assertEqual(set(record), {"headache", "runny nose", "fatigue"})
        self.assertTrue(all(entry["onset"] == "this morning" for entry in record.values()))
        self.assertEqual(reply.count("?"), 1)

    def test_rephrasing_does_not_duplicate(self):
        self.say("I have a sore throat")
        reply = self.say("my throat is scratchy too")
        self.assertIn("already have", reply)
        record = self.record()
        self.assertEqual(list(record), ["throat discomfort"])
        self.assertEqual(record["throat discomfort"]["terms"], ["sore throat", "my throat is scratchy"])

    def test_correction_updates_the_description(self):
        self.say("My throat hurts")
        reply = self.say("Actually, it is more like irritation than pain.")
        self.assertIn("updated that to throat irritation", reply)
        record = self.record()
        self.assertEqual(list(record), ["throat discomfort"])
        self.assertEqual(record["throat discomfort"]["description"], "throat irritation")

    def test_resolution_of_one_symptom_keeps_the_others(self):
        self.say("I have fever and a cough")
        reply = self.say("My fever is gone now")
        self.assertIn("fever has gone away", reply)
        record = self.record()
        self.assertEqual(record["fever"]["status"], "resolved")
        self.assertEqual(record["cough"]["status"], "present")

    def test_denied_symptom_is_recorded_as_denied(self):
        self.say("I have diarrhea")
        reply = self.say("I don't have a fever")
        self.assertIn("don't have fever", reply)
        self.assertEqual(self.record()["fever"]["status"], "denied")
        self.assertEqual(self.record()["diarrhea"]["status"], "present")

    def test_past_symptom_is_distinguished_and_can_become_current(self):
        self.say("I have a cough")
        reply = self.say("I had a headache last week")
        self.assertIn("still experiencing the headache", reply)
        self.assertEqual(self.record()["headache"]["status"], "past")
        self.say("yes")
        self.assertEqual(self.record()["headache"]["status"], "present")


class ContextUnderstandingTests(_ConversationCase):
    def test_getting_worse_refers_to_the_reported_symptom(self):
        self.say("I have a fever.")
        self.say("Last night")
        reply = self.say("It's getting worse.")
        self.assertIn("fever is getting worse", reply)
        self.assertEqual(self.record()["fever"]["progression"], "worse")

    def test_worse_answers_the_progression_question(self):
        generated = {"id": "ai_followup:fever-course", "kind": "ai_followup", "symptoms": [],
                     "text": "Has the fever been getting better, staying the same, or getting worse?",
                     "reason": {"tier": "assessment", "affects": ["assessment"]}, "required": False}
        with patch("app.clinical.consultation.question_candidates", return_value=[]):
            with patch("app.ai.ai_reasoning.propose_next_question", return_value={
                "provider": "groq", "status": "validated", "decision": "ask",
                "selected_question": generated,
            }):
                question = self.say("I have had a fever and cough for two days")
        self.assertIn(generated["text"], question)
        understanding = {
            "provider": "groq", "status": "validated", "groq_outcome": "ok",
            "understood_symptoms": [], "negated_symptoms": [], "uncertain_symptoms": [],
            "patient_context": [], "duration": None, "progression": "worse", "severity": None,
            "warning_signals": [], "unknown_facts": [], "corrected_symptoms": [],
        }
        with patch("app.ai.ai_reasoning.understand_patient_message", return_value=understanding):
            reply = self.say("Worse.")
        self.assertEqual(self.record()["fever"]["progression"], "worse")
        self.assertIn("fever", reply.lower())

    def test_still_experiencing_it(self):
        self.say("I had a fever yesterday")
        reply = self.say("Still experiencing it.")
        self.assertIn("fever", reply.lower())
        self.assertEqual(self.record()["fever"]["status"], "present")

    def test_also_my_throat(self):
        self.say("I have a cough since yesterday")
        reply = self.say("Also my throat")
        self.assertIn("added throat discomfort", reply)

    def test_not_anymore(self):
        self.say("I have a headache")
        reply = self.say("Not anymore")
        self.assertIn("headache has gone away", reply)
        self.assertEqual(self.record()["headache"]["status"], "resolved")

    def test_since_yesterday_and_same_as_before(self):
        self.say("I have a cough")
        self.say("Since yesterday")
        self.assertEqual(self.record()["cough"]["onset"], "yesterday")
        reply = self.say("Same as before")
        self.assertIn("about the same", reply)
        self.assertEqual(self.record()["cough"]["progression"], "same")

    def test_what_causes_it_during_symptoms_is_educational_and_adds_nothing(self):
        self.say("I have a fever since last night")
        reply = self.say("What causes it?")
        self.assertIn("several causes", reply)
        self.assertEqual(list(self.record()), ["fever"])

    def test_new_unrelated_question_is_answered_without_touching_the_record(self):
        self.say("I have a fever since last night")
        reply = self.say("What is diabetes?")
        self.assertIn("blood sugar", reply)
        self.assertEqual(list(self.record()), ["fever"])

    def test_follow_up_naming_a_specific_symptom(self):
        self.say("I have a cough and a headache since yesterday")
        reply = self.say("The headache is getting better")
        self.assertIn("headache is getting better", reply)
        record = self.record()
        self.assertEqual(record["headache"]["progression"], "better")
        self.assertIsNone(record["cough"]["progression"])

    def test_general_question_does_not_create_a_record(self):
        reply = self.say("What is influenza?")
        self.assertIn("viral infection", reply)
        self.assertEqual(self.record(), {})

    def test_i_think_i_have_flu_is_a_concern_not_a_diagnosis(self):
        reply = self.say("I think I have flu")
        self.assertIn("possibility, not a diagnosis", reply)
        self.assertEqual(self.record()["flu-like illness"]["status"], "possible")

    def test_third_party_symptoms_stay_out_of_the_record(self):
        self.say("I have a cough")
        self.say("My mother has a fever")
        self.assertEqual(list(self.record()), ["cough"])


class MedicineRestrictionTests(_ConversationCase):
    def test_unscoped_medicine_request_asks_for_symptoms_before_recommending(self):
        reply = self.say("What medicine should I take?")
        self.assertIn("what symptoms you're experiencing", reply)
        self.assertIn("safety questions", reply)
        self.assertNotRegex(reply, r"\b\d+\s*(?:mg|ml)\b")

    def test_symptom_reports_and_worsening_never_retrieve_products(self):
        with patch.object(medicine_retriever, "retrieve") as retrieve:
            for message in ("I have sneezing and a runny nose", "I also have a fever and diarrhea",
                            "It's getting worse", "What medicine should I take?"):
                self.say(message)
        retrieve.assert_not_called()
        shown = [reply for reply in self.replies if "medicine-grid" in reply]
        self.assertLessEqual(len(shown), 1)                    # oral rehydration solution for the diarrhoea, once
        self.assertTrue(all("Oral rehydration solution" in reply and reply.count("<article") == 1 for reply in shown))

    def test_medicine_question_waits_for_safety_checks(self):
        self.say("I have a headache")
        reply = self.say("What medicine should I take?")
        self.assertIn("safety checks", reply)
        self.assertIn("parent or guardian", reply)
        self.assertNotRegex(reply, r"\b\d+\s*(?:mg|ml)\b")

    def test_medicine_information_has_no_catalogue_cards(self):
        reply_html = self.client.post("/chat", json={"message": "Tell me about paracetamol"}).get_json()[
            "messages"][-1]["text"]
        self.assertNotIn("medicine-grid", reply_html)
        self.assertIn("can't give personal doses", _plain(reply_html))

    def test_dose_question_is_not_answered_with_a_personal_dose(self):
        self.say("I have a fever")
        reply = self.say("How much paracetamol should I take?")
        self.assertNotRegex(reply, r"\b\d+\s*(?:mg|ml)\b")
        self.assertTrue("personal dose" in reply or "can't give personal doses" in reply)

    def test_emergency_still_wins_during_a_symptom_conversation(self):
        self.say("I have a cough since yesterday")
        self.say("It's getting worse")
        # Groq is enabled only for the emergency turn: it must not be contacted.
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen") as urlopen:
                reply = self.say("Now I have difficulty breathing")
        urlopen.assert_not_called()
        self.assertIn("emergency", reply.lower())
        self.assertNotIn("medicine-grid", self.replies[-1])

    def test_yes_to_a_safety_question_escalates_locally(self):
        question = self.say("I have a sore throat")
        # Difficulty swallowing is asked on its own, distinguished from pain when swallowing.
        self.assertIn("difficulty swallowing", question)
        self.assertIn("rather than just pain when you swallow", question)
        self.assertNotIn("breathing", question)
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen") as urlopen:
                reply = self.say("yes")
        urlopen.assert_not_called()
        self.assertIn("emergency", reply)


class ResponseQualityTests(_ConversationCase):
    def test_one_question_per_reply_and_no_repeats(self):
        asked = []
        for message in ("I have fever since last night", "I also have throat irritation",
                        "No, just irritation", "ok", "ok", "ok"):
            reply = self.say(message)
            self.assertLessEqual(reply.count("?"), 1, reply)
            question = self.question_of(reply)
            if question and "Coming back to my earlier question" not in reply:
                # An unanswered safety question may be asked once more, and says so.
                self.assertNotIn(question, asked)
                asked.append(question)

    def test_does_not_ask_for_information_already_given(self):
        reply = self.say("I have a fever since last night")
        self.assertNotIn("When did", reply)
        self.say("I also have a cough since this morning")
        replies = [self.say("no") for _ in range(3)]
        self.assertFalse(any("When did your cough start" in r or "When did your fever start" in r
                             for r in replies))

    def test_new_symptom_is_acknowledged(self):
        self.say("I have a headache")
        reply = self.say("and I feel dizzy")
        self.assertIn("added dizziness", reply)

    def test_no_unconfirmed_diagnosis_is_claimed(self):
        for message in ("I have fever, cough, body aches and chills", "It's getting worse",
                        "I think I have the flu"):
            reply = self.say(message).lower()
            self.assertNotRegex(reply, r"\byou (?:have|probably have|likely have|may have) (?:the )?"
                                       r"(?:flu|influenza|covid|infection)\b")
            self.assertNotIn("diagnosed", reply)

    def test_desired_example_flow(self):
        first = self.say("I have fever since last night.")
        self.assertIn("fever", first)
        self.assertIn("last night", first)
        # The first question is the fever pathway's emergency screen, not a fixed questionnaire.
        self.assertIn("trouble breathing or chest pain", first)
        second = self.say("I also have throat irritation.")
        self.assertIn("added throat discomfort", second)
        self.assertIn("Coming back to my earlier question", second)
        third = self.say("No, just irritation.")
        self.assertIn("none of these: trouble breathing or chest pain", third)
        # Difficulty swallowing is a separate question from breathing and from painful swallowing.
        self.assertIn("rather than just pain when you swallow", third)
        fourth = self.say("No.")
        self.assertIn("no difficulty swallowing", fourth)
        # a fever that began last night has no course to report yet, so that is not asked
        self.assertNotIn("getting better, staying the same, or getting worse", fourth)
        self.assertIn("When did your throat discomfort start", fourth)
        later = self.say("It's getting worse since this morning.")
        self.assertEqual(self.record()["fever"]["progression"] or self.record()["throat discomfort"]["progression"],
                         "worse")
        self.assertIn("getting worse", later.lower())

    def test_summary_on_request(self):
        self.say("I have fever since last night")
        self.say("I also have a cough")
        reply = self.say("Can you give me a summary?")
        self.assertIn("fever: current, started last night", reply)
        self.assertIn("cough: current", reply)

    def test_topic_change_is_recognised(self):
        self.say("I have a cough since yesterday")
        reply = self.say("Hello, my name is Qirat")
        self.assertNotIn("cough", reply.lower())
        reply = self.say("What causes headaches?")
        self.assertIn("causes of headache", reply)
        self.assertNotIn("headache", self.record())


if __name__ == "__main__":
    unittest.main()
