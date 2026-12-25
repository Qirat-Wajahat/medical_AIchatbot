"""Consultation experience: short adaptive questioning, Groq reasoning with explicit
status, and medicine cards with real product images.

Run with GROQ_LLM_ENABLED=0; tests that need Groq replace the network call with a mock,
so no request leaves the machine and no API key is used.
"""

import io
import json
import os
import socket
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from app.main import app
from app.ai import ai_reasoning, groq_responder
from app.clinical import clinical_knowledge, consultation_report, product_examples
from app.tests.test_adaptive_consultation import _Case, _plain
from app.tests.test_consultation import _DOSE, without_pack_dose


def _questions(replies):
    return _Case.questions(replies)


# ------------------------------------------------------------------ Part 1: questioning

class FeverQuestioningTests(_Case):
    def complete(self, opening, answers=("No",) * 8):
        replies = [self.say(opening)]
        for answer in answers:
            if "consult-card" in self.raw[-1]:
                break
            replies.append(self.say(answer))
        self.assertIn("consult-card", self.raw[-1])
        return replies

    def test_fever_and_flu_regression_asks_only_required_questions(self):
        replies = self.complete("I've had fever and flu since last night.")
        asked = _questions(replies)
        self.assertEqual(len(asked), 2, asked)
        joined = " | ".join(asked).lower()
        self.assertIn("trouble breathing or chest pain", joined)
        for unneeded in ("bleeding", "getting better", "urine", "fluids", "cough", "other symptoms",
                         "how old", "pregnan", "temperature"):
            self.assertNotIn(unneeded, joined)
        self.assertIn("any medicine for this yet, and do you have any allergies", joined)

    def test_measured_temperature_and_medicine_volunteered_are_not_asked_again(self):
        replies = self.complete("I've had fever and flu since last night. It was 38.6 and I took Panadol "
                                "this morning.", answers=("No", "No allergies"))
        joined = " | ".join(_questions(replies)).lower()
        self.assertNotIn("temperature", joined)
        self.assertNotIn("taken any medicine", joined)
        self.assertEqual(self.cons()["profile"]["illness_medicines"]["items"][0]["name"], "Panadol")
        self.assertIn("Highest measured temperature: 38.6", replies[-1])
        self.assertRegex(replies[-1], r"Calpol tablets .*Already taken")

    def test_unknown_temperature_stays_unknown(self):
        replies = self.complete("I've had a fever since last night", answers=("No", "I don't know", "No"))
        # "I don't know" is not "not measured" and not a reading
        self.assertNotIn("Highest measured temperature", replies[-1])
        self.assertNotIn("has not been measured", replies[-1])

    def test_improving_fever_of_three_days_is_recorded_when_volunteered(self):
        replies = self.complete("I've had a fever with body aches for 3 days and it is getting better",
                                answers=("No", "No", "No"))
        self.assertEqual(self.symptoms()["fever"]["progression"], "better")
        self.assertIn("bleeding", " ".join(_questions(replies)).lower())   # day 3: dengue warning signs
        self.assertLessEqual(len(_questions(replies)), 5)

    def test_worsening_fever_is_flagged_when_volunteered(self):
        replies = self.complete("I've had a fever for 3 days and it is getting worse", answers=("No", "No", "No"))
        self.assertEqual(self.symptoms()["fever"]["progression"], "worse")
        self.assertIn("doctor", replies[-1].lower())

    def test_emergency_sign_stops_routine_questions(self):
        self.say("I've had fever and flu since last night.")
        reply = self.say("Yes, I'm having trouble breathing")
        self.assertIn("emergency", reply)
        self.assertNotIn("consult-card", self.raw[-1])
        self.assertNotIn("temperature", reply.lower())

    def test_unknown_allergies_are_kept_unknown(self):
        replies = self.complete("I've had fever and flu since last night.",
                                answers=("No", "I haven't taken anything and I'm not sure about allergies."))
        self.assertEqual(self.cons()["profile"]["allergies"]["status"], "not_sure")
        self.assertNotIn("no known allergies", replies[-1])

    def test_patient_corrects_an_answer(self):
        self.say("I've had a fever for 2 days")
        self.say("No")
        reply = self.say("Actually, it started 4 days ago")
        self.assertEqual(self.symptoms()["fever"]["onset"], "4 days ago")
        self.assertIn("4 days", reply)

    def test_several_symptoms_in_one_message(self):
        replies = self.complete("I have had a fever, body aches and a headache for two days, no cough.")
        record = self.symptoms()
        for key in ("fever", "body aches", "headache"):
            self.assertEqual(record[key]["status"], "present", key)
        self.assertEqual(record["cough"]["status"], "denied")
        joined = " | ".join(_questions(replies)).lower()
        self.assertNotIn("other symptoms", joined)
        self.assertNotIn("when did", joined)

    def test_very_short_answers(self):
        replies = self.complete("fever", answers=("today", "no", "no", "no", "no"))
        self.assertLessEqual(len(_questions(replies)), 5)

    def test_asking_for_medicine_options_after_the_summary(self):
        self.complete("I've had fever and flu since last night.")
        reply = self.say("Which medicine can I take?")
        self.assertIn("Paracetamol", reply)
        self.assertIn("medicine information again", reply)
        self.assertNotIn("consult-card", self.raw[-1])
        self.assertNotIn("Let me know if anything changes", reply)
        self.assertNotRegex(without_pack_dose(reply), _DOSE)

    def test_budget_and_reasons_are_recorded(self):
        self.complete("My throat hurts since two days", answers=("No", "No", "Same", "Mild", "No", "No"))
        qlog = self.cons().get("qlog") or []
        optional = [qid for qid, tier in qlog if tier == "assessment"]
        self.assertLessEqual(len(set(optional)), 3)


class LimbPainTests(_Case):
    """Pain in a hand, knee or other limb is understood without Groq."""

    def test_hand_pain_is_a_symptom_report(self):
        for text in ("im saying there a pain in my hand", "my hand hurts since this morning",
                     "my left shoulder is sore", "my knees are hurting"):
            with self.subTest(text=text):
                self.setUp()
                reply = self.say(text)
                self.assertNotIn("not sure I understood", reply)
                self.assertEqual(self.symptoms()["limb or joint pain"]["status"], "present")

    def test_back_pain_alone_is_a_symptom_report(self):
        reply = self.say("I have back pain since yesterday")
        self.assertNotIn("not sure I understood", reply)
        self.assertEqual(self.symptoms()["back pain"]["status"], "present")


class ContextDependentWarningTests(_Case):
    """Shivering or back pain is a kidney-infection warning only with urinary symptoms."""

    def test_hot_and_shivery_with_aches_is_a_fever_not_a_kidney_warning(self):
        reply = self.say("I've been feeling hot and shivery for two days and my whole body aches")
        self.assertNotIn("kidney", reply.lower())
        self.assertNotIn("urinary", reply.lower())
        self.assertEqual(self.symptoms()["fever"]["status"], "present")
        self.assertNotIn("kidney_infection_signs", self.warnings())

    def test_shivering_with_urinary_burning_still_warns(self):
        reply = self.say("It burns when I pee and I'm shivering with back pain")
        self.assertIn("kidneys", reply)
        self.assertEqual(self.warnings()["kidney_infection_signs"], "present")

    def test_shivering_reported_after_urinary_symptoms_warns(self):
        self.say("I have a burning feeling when passing urine since yesterday")
        self.say("No")
        reply = self.say("Yes, I am shivering")
        self.assertIn("kidneys", reply)


# ------------------------------------------------------------------ Part 2: Groq

class _FakeResponse(io.BytesIO):
    status = 200
    headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _chat_body(content: str) -> bytes:
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


class GroqOutcomeTests(unittest.TestCase):
    """The client says which failure happened; HTTP 200 alone is not success."""

    def setUp(self):
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit_test_value",
                                            "GROQ_MAX_RETRIES": "1", "GROQ_FALLBACK_MODELS": ""})
        self._env.start()
        groq_responder.guard.reset()

    def tearDown(self):
        self._env.stop()
        groq_responder.guard.reset()

    def call(self, effect):
        with patch("app.ai.groq_responder.urlopen", side_effect=effect):
            result = groq_responder.generate_structured_response("system", {"x": 1})
        return result, groq_responder.last_outcome()

    def test_rate_limited_model_falls_back_to_the_next_model(self):
        used = []

        def effect(request, timeout=None):
            model = json.loads(request.data)["model"]
            used.append(model)
            if model == "openai/gpt-oss-120b":
                raise HTTPError("https://api.groq.com", 429, "Too Many Requests", {"retry-after": "600"},
                                io.BytesIO(b'{"error": {"code": "rate_limit_exceeded"}}'))
            return _FakeResponse(_chat_body('{"a": 2}'))
        with patch.dict(os.environ, {"GROQ_MODEL": "openai/gpt-oss-120b",
                                     "GROQ_FALLBACK_MODELS": "qwen/qwen3.8-27b,openai/gpt-oss-20b"}):
            result, outcome = self.call(effect)
            self.assertEqual(result, {"a": 2})
            self.assertEqual(used, ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"])
            self.assertEqual(groq_responder.current_model(), "qwen/qwen3.8-27b")
            used.clear()
            self.call(effect)      # the exhausted model is skipped until its quota resets
            self.assertEqual(used, ["qwen/qwen3.8-27b"])

    def test_every_model_out_of_quota_is_reported_as_rate_limited(self):
        error = lambda *a, **k: (_ for _ in ()).throw(HTTPError(
            "https://api.groq.com", 429, "Too Many Requests", {}, io.BytesIO(b'{"error": {}}')))
        with patch.dict(os.environ, {"GROQ_FALLBACK_MODELS": "qwen/qwen3.8-27b"}):
            result, outcome = self.call(error)
            self.assertIsNone(result)
            self.assertEqual(outcome, "http_429_rate_limited")
            result, outcome = self.call(error)
            self.assertEqual(outcome, "http_429_rate_limited")

    def test_ok(self):
        result, outcome = self.call(lambda *a, **k: _FakeResponse(_chat_body('{"a": 1}')))
        self.assertEqual(result, {"a": 1})
        self.assertEqual(outcome, "ok")

    def test_http_200_with_non_json_content_is_invalid(self):
        result, outcome = self.call(lambda *a, **k: _FakeResponse(_chat_body("Sure! Here is the answer")))
        self.assertIsNone(result)
        self.assertEqual(outcome, "invalid_json")

    def test_http_200_with_a_json_list_is_not_an_object(self):
        result, outcome = self.call(lambda *a, **k: _FakeResponse(_chat_body("[1, 2]")))
        self.assertIsNone(result)
        self.assertEqual(outcome, "not_json_object")

    def test_timeout(self):
        result, outcome = self.call(URLError(socket.timeout("timed out")))
        self.assertIsNone(result)
        self.assertEqual(outcome, "timeout")

    def test_authentication_failure(self):
        error = HTTPError("https://api.groq.com", 401, "Unauthorized", {}, io.BytesIO(b'{"error": {}}'))
        result, outcome = self.call(error)
        self.assertIsNone(result)
        self.assertEqual(outcome, "http_401_authentication")

    def test_rate_limited(self):
        error = HTTPError("https://api.groq.com", 429, "Too Many Requests", {}, io.BytesIO(b"{}"))
        _result, outcome = self.call(error)
        self.assertEqual(outcome, "http_429_rate_limited")

    def test_groq_json_mode_rejection_is_invalid_output_and_retried(self):
        body = b'{"error": {"type": "invalid_request_error", "code": "json_validate_failed"}}'
        attempts = []

        def effect(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise HTTPError("https://api.groq.com", 400, "Bad Request", {}, io.BytesIO(body))
            return _FakeResponse(_chat_body('{"a": 2}'))
        with patch.dict(os.environ, {"GROQ_MAX_RETRIES": "2"}), patch("app.ai.groq_responder.time.sleep"):
            result, outcome = self.call(effect)
        self.assertEqual(result, {"a": 2})
        self.assertEqual(len(attempts), 2)
        with patch.dict(os.environ, {"GROQ_MAX_RETRIES": "1"}):
            _result, outcome = self.call(HTTPError("https://api.groq.com", 400, "Bad Request", {}, io.BytesIO(body)))
        self.assertEqual(outcome, "invalid_json")

    def test_disabled(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"}):
            self.assertIsNone(groq_responder.generate_structured_response("system", {}))
        self.assertEqual(groq_responder.last_outcome(), "disabled")

    def test_key_is_never_logged(self):
        error = HTTPError("https://api.groq.com", 401, "Unauthorized", {},
                          io.BytesIO(b'{"error": {"message": "Invalid API Key gsk_unit_test_value"}}'))
        with self.assertLogs("app.ai.groq_responder", level="INFO") as logs:
            self.call(error)
        self.assertNotIn("gsk_unit_test_value", "\n".join(logs.output))


class ReasoningValidationTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit_test_value"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_unavailable_groq_is_reported_as_fallback_with_its_cause(self):
        with patch("app.ai.ai_reasoning.generate_structured_response", return_value=None), \
                patch("app.ai.groq_responder.last_outcome", return_value="timeout"):
            result = ai_reasoning.understand_patient_message("I have a fever", deterministic_context={})
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["groq_outcome"], "timeout")

    def test_malformed_json_is_reported_as_invalid(self):
        with patch("app.ai.ai_reasoning.generate_structured_response", return_value=None), \
                patch("app.ai.groq_responder.last_outcome", return_value="invalid_json"):
            result = ai_reasoning.understand_patient_message("I have a fever", deterministic_context={})
        self.assertEqual(result["status"], "invalid")

    def test_schema_violation_is_invalid_and_unused(self):
        with patch("app.ai.ai_reasoning.generate_structured_response",
                   return_value={"understood_symptoms": "fever"}):
            result = ai_reasoning.understand_patient_message("I have a fever", deterministic_context={})
        self.assertEqual(result["status"], "invalid")
        self.assertIn("understood_symptoms must be a list", " ".join(result["validation_errors"]))
        self.assertNotIn("understood_symptoms", result)

    def test_assessment_must_cite_retrieved_patterns_and_patient_facts(self):
        patterns = [{"id": "viral_respiratory", "label": "A viral infection", "explanation": "x"}]
        response = {
            "explanations": [
                {"pattern_id": "viral_respiratory", "fit": "strong",
                 "supporting_facts": ["fever: current, started last night", "X-ray shows pneumonia"],
                 "contradicting_facts": [], "missing_information": [], "plain_summary": "Fits a virus."},
                {"pattern_id": "malaria", "fit": "strong", "supporting_facts": [], "plain_summary": "Invented."},
            ],
            "recommended_next_action": "self_care",
            "summary": "Most likely a viral infection that should settle.",
        }
        with patch("app.ai.ai_reasoning.generate_structured_response", return_value=response):
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": ["fever: current, started last night"]},
                clinical_evidence={"approved_patterns": patterns})
        self.assertEqual(result["status"], "validated")
        self.assertEqual([e["pattern_id"] for e in result["explanations"]], ["viral_respiratory"])
        self.assertEqual(result["explanations"][0]["supporting_facts"], ["fever: current, started last night"])
        self.assertEqual(result["explanations_dropped"], 1)

    def test_invalid_assessment_output_is_retried_once(self):
        good = {"explanations": [{"pattern_id": "p", "fit": "partial", "plain_summary": "Fits."}]}
        replies = iter([{"explanations_evaluation": []}, good])
        with patch("app.ai.ai_reasoning.generate_structured_response",
                   side_effect=lambda *a, **k: next(replies)) as call:
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []}, clinical_evidence={"approved_patterns": [{"id": "p"}]})
        self.assertEqual(result["status"], "validated")
        self.assertEqual(call.call_count, 2)

    def test_summary_never_recommends_medicines_or_ranks_causes(self):
        response = {"explanations": [{"pattern_id": "p", "fit": "partial", "plain_summary": "Fits."}],
                    "summary": "Your symptoms fit a common viral illness. This is most likely flu. You can use "
                               "paracetamol or ibuprofen, following the advice above. See a doctor if it gets worse."}
        with patch("app.ai.ai_reasoning.generate_structured_response", return_value=response):
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []},
                clinical_evidence={"approved_patterns": [{"id": "p"}], "medicines": ["Paracetamol (acetaminophen)"]})
        self.assertEqual(result["summary"], "Your symptoms fit a common viral illness. See a doctor if it gets worse.")

    def test_assessment_with_doses_is_filtered(self):
        response = {"explanations": [{"pattern_id": "p", "fit": "weak", "plain_summary": "Take 500 mg."}],
                    "recommended_next_action": "self_care", "summary": "Take two tablets every 6 hours."}
        with patch("app.ai.ai_reasoning.generate_structured_response", return_value=response):
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []}, clinical_evidence={"approved_patterns": [{"id": "p"}]})
        self.assertEqual(result["summary"], "")
        self.assertEqual(result["explanations"][0]["plain_summary"], "")


def _fake_groq(understanding=None, assessment=None, question=None, open_reply=None, uncovered=None,
               medicines=None):
    """A stand-in for the Groq call that answers each reasoning step."""
    def fake(system_prompt, payload, max_tokens=700):
        if "language-understanding" in system_prompt:
            return understanding(payload) if callable(understanding) else understanding
        if "handle what it could not understand" in system_prompt:
            return open_reply(payload) if callable(open_reply) else open_reply
        if "no reviewed pattern" in system_prompt:
            return uncovered(payload) if callable(uncovered) else uncovered
        if "treatment step" in system_prompt:
            return medicines(payload) if callable(medicines) else medicines
        if "next question" in system_prompt:
            return question(payload) if callable(question) else question
        if "review clinical evidence" in system_prompt:
            return assessment(payload) if callable(assessment) else assessment
        return None
    return fake


class GroqInfluenceTests(_Case):
    """Groq's validated output changes the consultation (with GROQ_LLM_ENABLED=0 for wording)."""

    def groq(self, **kw):
        return patch.multiple("app.ai.ai_reasoning", _reasoning_available=lambda: True,
                              generate_structured_response=_fake_groq(**kw))

    def test_understanding_adds_a_symptom_the_parser_missed(self):
        empty = {"understood_symptoms": [], "negated_symptoms": []}
        first = {"understood_symptoms": ["fever", "body aches"], "negated_symptoms": [],
                 "duration": "since last night"}
        calls = iter([first])
        with self.groq(understanding=lambda p: next(calls, empty),
                       question=lambda p: {"selected_question_id": p["deterministic_candidates"][0]["id"]}):
            reply = self.say("I've got a fever and everything hurts since last night")
        self.assertEqual(self.symptoms()["body aches"]["status"], "present")
        self.assertEqual(self.symptoms()["body aches"].get("src"), "ai")
        self.assertIn("tell me if I got that wrong", reply)
        trace = self.session()["ai_reasoning_trace"]
        self.assertEqual(trace["patient_message_understanding"], "validated")
        self.assertTrue(trace["understanding_influenced"])

    def test_message_the_rules_cannot_read_is_passed_to_groq(self):
        reading = {"understood_symptoms": ["limb or joint pain"], "negated_symptoms": [], "severity": "severe"}
        with self.groq(understanding=reading, question=None):
            reply = self.say("my thumb has been throbbing like crazy all week")
        self.assertNotIn("not sure I understood", reply)
        self.assertEqual(self.symptoms()["limb or joint pain"]["status"], "present")
        self.assertIn("I understood that you have limb or joint pain", reply)
        self.assertEqual(self.session()["ai_reasoning_trace"]["unclear_rescue"], "symptom_report")

    def test_groq_finding_no_symptom_keeps_the_clarifying_reply(self):
        with self.groq(understanding={"understood_symptoms": [], "negated_symptoms": []}, question=None):
            reply = self.say("what's the weather like in Lahore today")
        self.assertIn("not sure I understood", reply)
        self.assertEqual(self.symptoms(), {})

    def test_general_symptom_from_groq_is_made_specific(self):
        reading = {"understood_symptoms": ["body aches"], "negated_symptoms": []}
        with self.groq(understanding=reading, question=None):
            self.say("my wrist feels kind of weird and stiff")
        self.assertIn("limb or joint pain", self.symptoms())
        self.assertNotIn("body aches", self.symptoms())

    def test_ai_only_warning_signal_is_asked_not_declared(self):
        reading = {"understood_symptoms": ["fever"], "negated_symptoms": [],
                   "warning_signals": ["difficulty breathing"]}
        with self.groq(understanding=reading, question=None):
            reply = self.say("I have a fever since last night and I get puffed going up stairs")
        self.assertNotIn("emergency", reply.lower())
        self.assertEqual(self.warnings().get("difficulty_breathing"), "unclear")
        self.assertIn("?", reply)

    def test_groq_cannot_remove_what_the_patient_said(self):
        reading = {"understood_symptoms": [], "negated_symptoms": ["fever"]}
        with self.groq(understanding=reading, question=None):
            self.say("I have a fever since last night")
        self.assertEqual(self.symptoms()["fever"]["status"], "present")

    def test_validated_assessment_appears_in_the_card(self):
        def assessment(payload):
            pid = payload["explanations_to_review"][0]["pattern_id"]
            return {"explanations": [{"pattern_id": pid, "fit": "partial",
                                      "supporting_facts": payload["patient_facts"][:1],
                                      "contradicting_facts": [], "missing_information": ["temperature reading"],
                                      "plain_summary": "Your answers fit a common viral illness."}],
                    "recommended_next_action": "pharmacist",
                    "summary": "This looks like a common viral illness that usually settles in a week"}
        with self.groq(understanding={"understood_symptoms": [], "negated_symptoms": []},
                       question=lambda p: {"selected_question_id": p["deterministic_candidates"][0]["id"]},
                       assessment=assessment):
            reply = self.say("I've had fever and flu since last night.")
            for _ in range(6):
                if "consult-card" in self.raw[-1]:
                    break
                reply = self.say("No")
        self.assertIn("consult-card", self.raw[-1])
        self.assertIn("In short: This looks like a common viral illness", reply)
        self.assertIn("AI evidence review (partial fit)", reply)
        self.assertIn("checked against your answers", reply)

    def test_invalid_assessment_is_not_shown_and_says_so(self):
        with self.groq(understanding={"understood_symptoms": [], "negated_symptoms": []},
                       question=lambda p: {"selected_question_id": p["deterministic_candidates"][0]["id"]},
                       assessment={"explanations": "none", "summary": 3}):
            reply = self.say("I've had fever and flu since last night.")
            for _ in range(6):
                if "consult-card" in self.raw[-1]:
                    break
                reply = self.say("No")
        self.assertNotIn("AI evidence review", reply)
        self.assertIn("failed validation and was not used", reply)
        self.assertEqual(self.session()["ai_reasoning_trace"]["assessment"], "invalid")

    def test_deterministic_fallback_card(self):
        replies = [self.say("I've had fever and flu since last night.")]
        for _ in range(6):
            if "consult-card" in self.raw[-1]:
                break
            replies.append(self.say("No"))
        self.assertIn("produced by the clinical rules only", replies[-1])
        self.assertEqual(self.session()["ai_reasoning_trace"]["assessment"], "fallback")


# ------------------------------------------------------------------ Part 3: medicine cards

_NO_SYMPTOMS = {"understood_symptoms": [], "negated_symptoms": []}


class GroqBeyondTheRulesTests(_Case):
    """Groq answers what the rules cannot: unknown symptoms, unusual wording, non-health messages,
    and symptoms with no clinical pattern. Its text is filtered and labelled."""

    def groq(self, **kw):
        kw.setdefault("understanding", _NO_SYMPTOMS)
        self.calls = []
        fake = _fake_groq(**kw)

        def counting(system_prompt, payload, max_tokens=700):
            self.calls.append(system_prompt[:40])
            return fake(system_prompt, payload, max_tokens)
        return patch.multiple("app.ai.ai_reasoning", _reasoning_available=lambda: True,
                              generate_structured_response=counting)

    def test_unknown_symptom_gets_an_ai_reply_and_the_conversation_continues(self):
        first = {"kind": "symptom", "reply": "I'm sorry your eye is red and watery. Is it itchy or painful?",
                 "asked_question": "yes", "urgency": "routine"}
        second = {"kind": "symptom", "reply": "Red, itchy, watery eyes are often caused by an allergy or a viral "
                  "infection. See a doctor if your vision changes.", "asked_question": "no"}
        replies = iter([first, second])
        with self.groq(open_reply=lambda p: next(replies)):
            reply = self.say("my eye is red and watery since yesterday")
            self.assertIn("Is it itchy or painful?", reply)
            self.assertIn("Written by the AI model", reply)
            self.assertEqual(self.session()["open_consult"]["questions"], 1)
            # "itchy" is a symptom the rules know, but in this conversation it describes the eye.
            reply = self.say("a bit itchy and no pain")
        self.assertIn("often caused by an allergy", reply)
        self.assertEqual(self.symptoms(), {})
        self.assertEqual(self.session()["ai_reasoning_trace"]["open_reply"], "validated")

    def test_a_symptom_the_rules_screen_hands_over_to_the_rules(self):
        reply_one = {"kind": "symptom", "reply": "I'm sorry about your eye. When did it start?"}
        with self.groq(open_reply=reply_one):
            self.say("my eye is red and watery")
            reply = self.say("I also have a fever since last night")
        self.assertEqual(self.symptoms()["fever"]["status"], "present")
        self.assertNotIn("open_consult", self.session())
        self.assertNotIn("Written by the AI model", reply)

    def test_doses_medicine_instructions_brands_and_diagnoses_are_removed(self):
        unsafe = {"kind": "symptom", "reply": "Toothache is often caused by decay. Take ibuprofen for the pain. "
                  "Use 500 mg every 6 hours. You probably have an abscess. A dentist can check it soon."}
        with self.groq(open_reply=unsafe), patch("app.clinical.condition_medicines.find", return_value=[]):
            reply = self.say("mere daant mein bohat dard hai")
        self.assertIn("often caused by decay", reply)
        self.assertIn("A dentist can check it soon", reply)
        for removed in ("ibuprofen", "500 mg", "probably have"):
            self.assertNotIn(removed, reply)

    def test_urgent_reply_adds_the_rules_written_urgent_note(self):
        urgent = {"kind": "symptom", "reply": "Sudden loss of vision needs to be checked quickly.", "urgency": "urgent"}
        with self.groq(open_reply=urgent):
            reply = self.say("I suddenly can't see properly out of one eye")
        self.assertIn("1122", reply)

    def test_non_health_message_gets_a_short_redirect_without_the_ai_label(self):
        redirect = {"kind": "not_health", "reply": "I can only help with health questions. How are you feeling?"}
        with self.groq(open_reply=redirect):
            reply = self.say("whats the weather like in Lahore today")
        self.assertIn("How are you feeling?", reply)
        self.assertNotIn("Written by the AI model", reply)
        self.assertNotIn("open_consult", self.session())   # a non-health reply does not start a consultation

    def test_unavailable_or_invalid_groq_keeps_the_rules_reply(self):
        for answer in (None, {"kind": "symptom", "reply": "Take 2 tablets."}, {"something": "else"}):
            with self.subTest(answer=answer):
                self.setUp()
                with self.groq(open_reply=answer):
                    reply = self.say("whats the weather like in Lahore today")
                self.assertIn("not sure I understood", reply)

    def test_reply_without_kind_still_continues_the_conversation(self):
        replies = iter([{"reply": "I'm sorry about your tooth. When did the pain start?"},
                        {"reply": "Tooth pain is often caused by decay or a gum problem. Please see a dentist."}])
        with self.groq(open_reply=lambda p: next(replies)):
            first = self.say("mere daant mein bohat dard hai")
            second = self.say("2 din se")
        self.assertIn("Written by the AI model", first)
        self.assertIn("often caused by decay", second)
        self.assertEqual(self.session()["open_consult"]["turns"], 2)

    def test_no_pain_does_not_deny_every_kind_of_pain(self):
        reading = {"understood_symptoms": ["itching"],
                   "negated_symptoms": ["abdominal pain", "back pain", "headache", "body aches"]}
        with self.groq(understanding=reading, open_reply=None, question=None):
            reply = self.say("a bit itchy and no pain")
        self.assertNotIn("back pain", reply)
        self.assertNotIn("back pain", self.symptoms())

    def test_reply_about_the_request_itself_is_rejected(self):
        meta = {"reply": "The provided text block was cut off and did not contain a valid JSON structure."}
        with self.groq(open_reply=meta):
            reply = self.say("whats the weather like in Lahore today")
        self.assertNotIn("JSON", reply)
        self.assertIn("not sure I understood", reply)

    def test_groq_failure_mid_conversation_does_not_switch_to_unrelated_rules(self):
        replies = iter([{"reply": "I'm sorry your eye is red. Is it itchy or painful?"}, None, None, None, None])
        with self.groq(open_reply=lambda p: next(replies)):
            self.say("my eye is red and watery since yesterday")
            reply = self.say("it is itchy, no pain")
        self.assertIn("could not answer just now", reply)
        self.assertEqual(self.symptoms(), {})
        self.assertNotIn("open_consult", self.session())

    def test_empty_reply_is_retried(self):
        replies = iter([{"reply": ""}, {"reply": "I'm sorry your eye is red. Is it itchy or painful?"}])
        with self.groq(open_reply=lambda p: next(replies)):
            reply = self.say("my eye is red and watery since yesterday")
        self.assertIn("Is it itchy or painful?", reply)

    def test_reply_under_an_unknown_field_is_used(self):
        with self.groq(open_reply={"type": "symptom", "patient_response": "I'm sorry your eye is red. Is it itchy?"}):
            reply = self.say("my eye is red and watery since yesterday")
        self.assertIn("Is it itchy?", reply)

    def test_renamed_reply_field_is_accepted(self):
        with self.groq(open_reply={"message": "I can help with health questions. How are you feeling today?"}):
            reply = self.say("whats the weather like in Lahore today")
        self.assertIn("How are you feeling today?", reply)

    def test_symptom_without_a_clinical_pattern_gets_ai_possible_causes_once(self):
        uncovered = {"possible_causes": [{"name": "Muscle strain", "why": "Pain after using the hand a lot."},
                                         {"name": "Take 400 mg ibuprofen", "why": "x"}],
                     "self_care": ["Rest the hand", "Use 2 tablets"], "see_doctor_if": ["The hand swells"]}
        with self.groq(uncovered=uncovered, assessment=None, question=None), \
                patch("app.clinical.condition_medicines.find", return_value=[]):
            reply = self.say("my back hurts since this morning")
            self.assertIn("allergies", reply)        # asked before any medicine is named
            self.say("no medicine, no allergies")
            card = next(raw for raw in reversed(self.raw) if "Possible explanations" in raw)
            calls = [c for c in self.calls if c.startswith("You support")]
            self.client.get("/")          # the card is rendered again: the cached result is reused
            self.assertEqual(len([c for c in self.calls if c.startswith("You support")]), len(calls))
        text = _plain(card)
        self.assertIn("Muscle strain", text)
        self.assertIn("written by the AI model", text)
        self.assertIn("Rest the hand", text)
        self.assertIn("The hand swells", text)
        self.assertNotIn("400 mg", text)
        self.assertNotIn("2 tablets", text)
        self.assertEqual(len(calls), 1)


class GeneralPhysicianMedicineTests(_Case):
    """Every possible condition gets medicine information with a product photo; the safety rules, not
    the AI, decide how each medicine is shown."""

    # These tests are about an illness that the medicine guide does not know, so the AI model names the medicines.
    def setUp(self):
        super().setUp()
        unknown = patch("app.clinical.condition_medicines.find", return_value=[])
        unknown.start()
        self.addCleanup(unknown.stop)

    BACK = ["my back hurts since this morning", "mild", "same", "no", "no", "no", "no"]

    def groq(self, medicines, uncovered=None):
        uncovered = uncovered or {"possible_causes": [{"name": "Muscle strain", "why": "Pain after use."}]}
        return patch.multiple("app.ai.ai_reasoning", _reasoning_available=lambda: True,
                              generate_structured_response=_fake_groq(
                                  understanding=_NO_SYMPTOMS, uncovered=uncovered, question=None, assessment=None,
                                  medicines=medicines))

    def card(self):
        return next(raw for raw in reversed(self.raw) if "Medicine information" in raw)

    def test_condition_without_a_protocol_gets_medicines_with_photos(self):
        options = {"options": [
            {"condition": "Muscle strain", "ingredient": "ibuprofen", "brands": ["Brufen"], "form": "tablet",
             "purpose": "Eases pain and swelling.", "prescription_only": False},
            {"condition": "Muscle strain", "ingredient": "diclofenac gel", "brands": ["Voltral Emulgel"],
             "form": "gel", "purpose": "Pain relief rubbed on the skin.", "prescription_only": False},
            {"condition": "Muscle strain", "ingredient": "amoxicillin", "brands": ["Augmentin"], "form": "tablet",
             "purpose": "Treats bacterial infection.", "prescription_only": True}]}
        with self.groq(options):
            self.run_script(self.BACK)
        card = self.card()
        text = _plain(card)
        self.assertIn("Brufen", text)
        self.assertRegex(card, r'<img src="/product-image/c\d+"')
        self.assertIn("Suggested by the AI model (Groq)", text)
        self.assertIn("Prescription only", text)
        self.assertIn("Only a doctor can prescribe this", text)
        self.assertIn("A doctor may consider these prescription medicines", text)
        self.assertNotIn("No matching care guidance", text)
        self.assertEqual(self.session()["ai_reasoning_trace"]["medicine_suggestions"], "validated")

    def test_allergy_rules_out_an_ai_suggested_medicine(self):
        options = {"options": [{"condition": "Muscle strain", "ingredient": "ibuprofen", "brands": ["Brufen"],
                                "form": "tablet", "purpose": "Eases pain.", "prescription_only": False}]}
        script = ["my back hurts since this morning", "mild", "same", "no", "no",
                  "no medicine yet, I am allergic to ibuprofen", "no", "no"]
        with self.groq(options):
            self.run_script(script)
        text = _plain(self.card())
        self.assertIn("Avoid", text)
        self.assertIn("allergy to ibuprofen", text)
        self.assertNotIn("these non-prescription medicines may help: Ibuprofen", text)

    def test_unknown_medicine_is_shown_only_with_a_pharmacist_check(self):
        options = {"options": [{"condition": "Dry eye", "ingredient": "artificial tears", "brands": ["Systane"],
                                "form": "drops", "purpose": "Keeps the eye moist.", "prescription_only": False}]}
        with self.groq(options):
            self.run_script(self.BACK)
        text = _plain(self.card())
        self.assertIn("Ask a pharmacist first", text)
        self.assertIn("Tearkool", text)
        self.assertIn("not in my verified medicine list", text)

    def test_doses_are_removed_from_names_and_purposes(self):
        options = {"options": [{"condition": "Muscle strain", "ingredient": "ibuprofen 400 mg",
                                "brands": ["Brufen"], "purpose": "Take 2 tablets."}]}
        with self.groq(options):
            self.run_script(self.BACK)
        text = _plain(self.card())
        self.assertIn("Ibuprofen", text)
        self.assertNotIn("400 mg", text)
        self.assertNotIn("Take 2 tablets", text)

    def test_unusable_options_are_invalid(self):
        with self.groq({"options": [{"condition": "x", "ingredient": ""}]}):
            self.run_script(self.BACK)
        self.assertEqual(self.session()["ai_reasoning_trace"]["medicine_suggestions"], "invalid")

    def test_renamed_fields_are_accepted(self):
        renamed = {"medicines": [{"generic_name": "paracetamol", "brand_names": ["Panadol"], "form": "tablet",
                                  "purpose": "Pain relief.", "prescription_only": False}]}
        with self.groq(renamed, uncovered={"causes": [{"cause": "Muscle strain", "reason": "After use."}]}):
            self.run_script(self.BACK)
        text = _plain(self.card())
        self.assertIn("Paracetamol", text)
        self.assertIn("Muscle strain", text)

    def test_ai_led_conversation_ends_with_medicine_cards(self):
        replies = iter([{"reply": "I'm sorry your eye is red. Is it itchy or painful?"},
                        {"reply": "A red, itchy eye is often caused by an allergy. Cold compresses can help."}])
        options = {"options": [{"condition": "Allergic conjunctivitis", "ingredient": "artificial tears",
                                "brands": ["Systane"], "form": "drops", "purpose": "Soothes the eye.",
                                "prescription_only": False}]}
        with patch.multiple("app.ai.ai_reasoning", _reasoning_available=lambda: True,
                            generate_structured_response=_fake_groq(understanding=_NO_SYMPTOMS,
                                                                    open_reply=lambda p: next(replies),
                                                                    medicines=options)):
            first = self.say("my eye is red and watery since yesterday")
            second = self.say("itchy, no pain")
            third_raw = self.raw[-1]
        self.assertNotIn("Medicine information", first)
        self.assertIn("Medicine information", second)
        self.assertIn("Tearkool", second)          # the checked photo comes before a brand search
        self.assertRegex(third_raw, r'<img src="/product-image/c\d+"')

    def test_dengue_caution_rules_out_nsaids_the_database_does_not_know(self):
        from app.clinical import consultation
        from app.conversation import patient_profile
        plan = {"medicines": [], "emergency": False}
        suggestions = {"status": "validated", "options": [
            {"condition": "Dengue", "ingredient": "ketoprofen", "brands": [], "form": "tablets", "purpose": "",
             "prescription_only": False},
            {"condition": "Dengue", "ingredient": "ibuprofen", "brands": ["Brufen"], "form": "tablets",
             "purpose": "", "prescription_only": False}]}
        consultation.add_ai_medicines(plan, suggestions, patient_profile.new_profile(), ["dengue"])
        self.assertEqual([m["status"] for m in plan["medicines"]], ["avoid", "avoid"])

    def test_emergency_gets_no_medicines(self):
        from app.clinical import consultation
        from app.conversation import patient_profile
        plan = {"medicines": [], "emergency": True}
        consultation.add_ai_medicines(plan, {"status": "validated", "options": [
            {"condition": "x", "ingredient": "paracetamol", "brands": [], "form": None, "purpose": "",
             "prescription_only": False}]}, patient_profile.new_profile(), [])
        self.assertEqual(plan["medicines"], [])

    def test_catalogue_photo_is_served_from_this_app(self):
        example = product_examples.find_catalogue_product(["Systane"])
        self.assertIsNotNone(example)
        with patch("app.clinical.product_examples.fetch_image", return_value=(b"\xff\xd8x", "image/jpeg")):
            response = app.test_client().get(example["image_path"])
        self.assertEqual(response.status_code, 200)


class SessionCookieTests(_Case):
    def test_long_conversation_keeps_the_cookie_under_the_browser_limit(self):
        script = ["I have had fever and flu since last night", "No", "No", "No", "No", "what about paracetamol",
                  "tell me about ibuprofen", "I also have a sore throat", "getting worse",
                  "my name is Ali and I am 25", "thanks", "what is dengue", "what are the symptoms of diabetes",
                  "I have a headache too", "it is severe", "what is malaria", "tell me about cetirizine"]
        self.run_script(script)
        self.assertLess(max(self.cookies), 4093)
        self.assertEqual(self.symptoms()["fever"]["status"], "present")   # the consultation itself is kept


class MedicineCardTests(unittest.TestCase):
    def setUp(self):
        clinical_knowledge.reload()

    def med(self, **extra):
        base = {"ingredient": "paracetamol", "name": "Paracetamol (acetaminophen)", "purpose": "To reduce fever",
                "status": "option", "notes": [], "cautions": [], "warnings": [], "sources": []}
        base.update(extra)
        return base

    def test_examples_are_exact_single_ingredient_catalogue_products(self):
        for ingredient in ("paracetamol", "ibuprofen", "cetirizine", "oral rehydration salts"):
            example = product_examples.example_for(ingredient)
            self.assertIsNotNone(example, ingredient)
            self.assertTrue(example["image"].startswith("https://"), ingredient)
            self.assertTrue(example["product_url"].startswith("https://www.dvago.pk/p/"), ingredient)
        self.assertIsNone(product_examples.example_for("loratadine"))   # no verified product: no photo

    def test_card_shows_image_generic_name_and_product_link(self):
        med = self.med(example=product_examples.example_for("paracetamol"))
        html = consultation_report._medicine_cards({"medicines": [med]})
        self.assertIn('<img src="/product-image/paracetamol"', html)          # served from this app
        self.assertIn('href="https://www.dvago.pk/p/calpol-tablets-500-mg-200s"', html)
        self.assertIn("Calpol tablets", html)
        self.assertIn("Paracetamol (acetaminophen)", html)
        self.assertIn("consult-med-image-fallback", html)          # broken-image fallback present
        self.assertNotRegex(without_pack_dose(_plain(html)), _DOSE)

    def test_image_route_serves_only_mapped_images(self):
        product_examples._cache.clear()

        class Photo(io.BytesIO):
            status = 200
            headers = {"Content-Type": "image/jpeg"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        seen = []

        def opener(request, timeout):
            seen.append(request.full_url)
            return Photo(b"\xff\xd8jpeg-bytes")
        with patch("app.clinical.product_examples.urlopen", opener):
            client = app.test_client()
            ok = client.get("/product-image/paracetamol")
            again = client.get("/product-image/paracetamol")
            missing = client.get("/product-image/not-a-medicine")
            traversal = client.get("/product-image/..%2f..%2fapp%2fmain.py")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.mimetype, "image/jpeg")
        self.assertEqual(again.data, b"\xff\xd8jpeg-bytes")
        self.assertEqual(seen, ["https://dvago-assets.s3.ap-southeast-1.amazonaws.com/ProductsImages/07778-1.jpg"])
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(traversal.status_code, 404)
        product_examples._cache.clear()

    def test_image_route_rejects_non_images_and_failures(self):
        product_examples._cache.clear()

        class Page(io.BytesIO):
            status = 200
            headers = {"Content-Type": "text/html"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        with patch("app.clinical.product_examples.urlopen", lambda r, timeout: Page(b"<html>")):
            self.assertEqual(app.test_client().get("/product-image/ibuprofen").status_code, 404)
        product_examples._cache.clear()
        with patch("app.clinical.product_examples.urlopen", side_effect=URLError("reset")):
            self.assertEqual(app.test_client().get("/product-image/ibuprofen").status_code, 404)
        product_examples._cache.clear()

    def test_missing_image_uses_a_labelled_placeholder(self):
        html = consultation_report._medicine_cards({"medicines": [self.med(example=None)]})
        self.assertIn("No verified product image available", html)
        self.assertNotIn("<img", html)

    def test_unsafe_image_urls_are_rejected(self):
        for url in ("http://example.com/x.jpg", "javascript:alert(1)", "/relative.png", ""):
            html = consultation_report._medicine_cards({"medicines": [self.med(
                example={"product_name": "X", "image": url, "product_url": "javascript:x"})]})
            self.assertNotIn("<img", html, url)
            self.assertNotIn("javascript:", html, url)

    def test_avoided_medicine_gets_no_product_photo(self):
        html = consultation_report._medicine_cards({"medicines": [self.med(
            ingredient="ibuprofen", name="Ibuprofen", status="avoid", notes=["Until dengue has been ruled out."],
            example=product_examples.example_for("ibuprofen"))]})
        self.assertNotIn("<img", html)
        self.assertIn("Avoid", html)

    def test_a_personal_dose_is_shown_only_from_an_approved_protocol(self):
        med = self.med(example=product_examples.example_for("paracetamol"))
        plan = {"medicines": [med], "rx": {"eligible": True, "items": [
            {"ingredient": "paracetamol", "strength": "500 mg", "dose": "1 tablet", "frequency": "every 6 hours"}]}}
        html = consultation_report._medicine_cards(plan)
        self.assertIn("1 tablet", html)
        self.assertIn("waiting for a clinician", html)
        plan["rx"]["eligible"] = False
        self.assertNotIn("1 tablet", consultation_report._medicine_cards(plan))


if __name__ == "__main__":
    unittest.main()
