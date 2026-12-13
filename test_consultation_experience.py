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

from app_flask import app
from services import ai_reasoning, clinical_knowledge, consultation_report, groq_responder, product_examples
from test_adaptive_consultation import _Case, _plain
from test_consultation import _DOSE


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

    def test_fever_and_flu_regression_asks_three_questions(self):
        # Before: 9 questions (breathing/chest, bleeding, progression, temperature, fluids,
        # other symptoms, cough, medicines, allergies).
        replies = self.complete("I've had fever and flu since last night.")
        asked = _questions(replies)
        self.assertEqual(len(asked), 3, asked)
        joined = " | ".join(asked).lower()
        self.assertIn("trouble breathing or chest pain", joined)
        for unneeded in ("bleeding", "getting better", "urine", "fluids", "cough", "other symptoms",
                         "how old", "pregnan"):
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

    def test_improving_fever_of_three_days(self):
        replies = self.complete("I've had a fever with body aches for 3 days",
                                answers=("No", "It's getting better", "No", "No"))
        self.assertEqual(self.symptoms()["fever"]["progression"], "better")
        self.assertIn("bleeding", " ".join(_questions(replies)).lower())   # day 3: dengue warning signs
        self.assertLessEqual(len(_questions(replies)), 5)

    def test_worsening_fever_is_flagged(self):
        replies = self.complete("I've had a fever for 3 days", answers=("No", "Getting worse", "No", "No"))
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
                                answers=("No", "No", "I haven't taken anything", "I'm not sure"))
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
        self.assertNotRegex(reply, _DOSE)

    def test_budget_and_reasons_are_recorded(self):
        self.complete("My throat hurts since two days", answers=("No", "No", "Same", "Mild", "No", "No"))
        qlog = self.cons().get("qlog") or []
        optional = [qid for qid, tier in qlog if tier == "assessment"]
        self.assertLessEqual(len(set(optional)), 3)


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
                                            "GROQ_MAX_RETRIES": "1"})
        self._env.start()
        groq_responder.guard.reset()

    def tearDown(self):
        self._env.stop()
        groq_responder.guard.reset()

    def call(self, effect):
        with patch("services.groq_responder.urlopen", side_effect=effect):
            result = groq_responder.generate_structured_response("system", {"x": 1})
        return result, groq_responder.last_outcome()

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
        with patch.dict(os.environ, {"GROQ_MAX_RETRIES": "2"}), patch("services.groq_responder.time.sleep"):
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
        with self.assertLogs("services.groq_responder", level="INFO") as logs:
            self.call(error)
        self.assertNotIn("gsk_unit_test_value", "\n".join(logs.output))


class ReasoningValidationTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit_test_value"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_unavailable_groq_is_reported_as_fallback_with_its_cause(self):
        with patch("services.ai_reasoning.generate_structured_response", return_value=None), \
                patch("services.groq_responder.last_outcome", return_value="timeout"):
            result = ai_reasoning.understand_patient_message("I have a fever", deterministic_context={})
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["groq_outcome"], "timeout")

    def test_malformed_json_is_reported_as_invalid(self):
        with patch("services.ai_reasoning.generate_structured_response", return_value=None), \
                patch("services.groq_responder.last_outcome", return_value="invalid_json"):
            result = ai_reasoning.understand_patient_message("I have a fever", deterministic_context={})
        self.assertEqual(result["status"], "invalid")

    def test_schema_violation_is_invalid_and_unused(self):
        with patch("services.ai_reasoning.generate_structured_response",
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
        with patch("services.ai_reasoning.generate_structured_response", return_value=response):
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
        with patch("services.ai_reasoning.generate_structured_response",
                   side_effect=lambda *a, **k: next(replies)) as call:
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []}, clinical_evidence={"approved_patterns": [{"id": "p"}]})
        self.assertEqual(result["status"], "validated")
        self.assertEqual(call.call_count, 2)

    def test_summary_never_recommends_medicines_or_ranks_causes(self):
        response = {"explanations": [{"pattern_id": "p", "fit": "partial", "plain_summary": "Fits."}],
                    "summary": "Your symptoms fit a common viral illness. This is most likely flu. You can use "
                               "paracetamol or ibuprofen, following the advice above. See a doctor if it gets worse."}
        with patch("services.ai_reasoning.generate_structured_response", return_value=response):
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []},
                clinical_evidence={"approved_patterns": [{"id": "p"}], "medicines": ["Paracetamol (acetaminophen)"]})
        self.assertEqual(result["summary"], "Your symptoms fit a common viral illness. See a doctor if it gets worse.")

    def test_assessment_with_doses_is_filtered(self):
        response = {"explanations": [{"pattern_id": "p", "fit": "weak", "plain_summary": "Take 500 mg."}],
                    "recommended_next_action": "self_care", "summary": "Take two tablets every 6 hours."}
        with patch("services.ai_reasoning.generate_structured_response", return_value=response):
            result = ai_reasoning.assess_possible_conditions(
                patient_context={"facts": []}, clinical_evidence={"approved_patterns": [{"id": "p"}]})
        self.assertEqual(result["summary"], "")
        self.assertEqual(result["explanations"][0]["plain_summary"], "")


def _fake_groq(understanding=None, assessment=None, question=None):
    """A stand-in for the Groq call that answers each reasoning step."""
    def fake(system_prompt, payload, max_tokens=700):
        if "language-understanding" in system_prompt:
            return understanding(payload) if callable(understanding) else understanding
        if "next question" in system_prompt:
            return question(payload) if callable(question) else question
        if "review clinical evidence" in system_prompt:
            return assessment(payload) if callable(assessment) else assessment
        return None
    return fake


class GroqInfluenceTests(_Case):
    """Groq's validated output changes the consultation (with GROQ_LLM_ENABLED=0 for wording)."""

    def groq(self, **kw):
        return patch.multiple("services.ai_reasoning", _reasoning_available=lambda: True,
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
        self.assertNotRegex(_plain(html), _DOSE)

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
        with patch("services.product_examples.urlopen", opener):
            client = app.test_client()
            ok = client.get("/product-image/paracetamol")
            again = client.get("/product-image/paracetamol")
            missing = client.get("/product-image/not-a-medicine")
            traversal = client.get("/product-image/..%2f..%2fapp_flask.py")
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
        with patch("services.product_examples.urlopen", lambda r, timeout: Page(b"<html>")):
            self.assertEqual(app.test_client().get("/product-image/ibuprofen").status_code, 404)
        product_examples._cache.clear()
        with patch("services.product_examples.urlopen", side_effect=URLError("reset")):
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

    def test_dose_is_shown_only_from_an_approved_protocol(self):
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
