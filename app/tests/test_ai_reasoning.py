import os
import unittest
from unittest.mock import patch

from app.ai import ai_reasoning


class AIReasoningTests(unittest.TestCase):
    def test_message_understanding_is_deterministic_fallback_without_api_key(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1"}, clear=False):
            os.environ.pop("GROQ_API_KEY", None)
            result = ai_reasoning.understand_patient_message(
                "I cannot swallow my saliva",
                deterministic_context={"confirmed_symptoms": ["being unable to swallow or drooling"]},
            )
        self.assertEqual(result["provider"], "deterministic")
        self.assertEqual(result["status"], "fallback")

    def test_malformed_structured_values_are_filtered(self):
        mocked = {
            "understood_symptoms": ["fever", "invented syndrome", 42],
            "negated_symptoms": ["difficulty breathing"],
            "uncertain_symptoms": ["headache"],
            "patient_context": ["two days", "take 500 mg paracetamol"],
            "warning_signals": ["cannot swallow saliva"],
            "unknown_facts": [],
        }
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response", return_value=mocked):
                result = ai_reasoning.understand_patient_message(
                    "I have fever but cannot swallow saliva",
                    deterministic_context={"confirmed_symptoms": ["fever"]},
                )
        self.assertEqual(result["provider"], "groq")
        self.assertIn("fever", result["understood_symptoms"])
        self.assertNotIn("invented syndrome", result["understood_symptoms"])
        self.assertNotIn("take 500 mg paracetamol", result["patient_context"])

    def test_question_selection_must_match_deterministic_candidate(self):
        candidate = {"id": "onset:fever", "text": "When did the fever start?",
                     "reason": {"affects": ["assessment"]}}
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response",
                       return_value={"selected_question_id": "invented", "why": "unsafe"}):
                result = ai_reasoning.propose_next_question(
                    patient_context={"confirmed_symptoms": ["fever"]},
                    deterministic_candidates=[candidate],
                )
        self.assertIsNone(result["selected_question"])

    def test_groq_can_choose_another_eligible_question(self):
        first = {"id": "progression:fever", "text": "Is the fever getting better?",
                 "reason": {"affects": ["assessment"]}, "required": False}
        second = {"id": "focus:temperature", "text": "Have you measured your temperature?",
                  "reason": {"affects": ["assessment"]}, "required": False}
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response",
                       return_value={"selected_question_id": second["id"], "why": "Useful now"}):
                result = ai_reasoning.propose_next_question(
                    patient_context={"confirmed_symptoms": ["fever"]},
                    deterministic_candidates=[first, second],
                )
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["selected_question"]["id"], second["id"])
        self.assertEqual(result["decision"], "ask")

    def test_optional_questions_may_be_skipped_but_required_checks_cannot(self):
        optional = {"id": "progression:fever", "text": "Is the fever getting better?",
                    "reason": {"affects": ["assessment"]}, "required": False}
        required = {"id": "warning:difficulty_breathing", "text": "Are you having trouble breathing?",
                    "reason": {"tier": "safety", "affects": ["safety"]}, "required": True}
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response",
                       return_value={"selected_question_id": None, "why": "No material gap"}):
                skipped = ai_reasoning.propose_next_question(
                    patient_context={"confirmed_symptoms": ["fever"]},
                    deterministic_candidates=[optional],
                )
                refused = ai_reasoning.propose_next_question(
                    patient_context={"confirmed_symptoms": ["fever"]},
                    deterministic_candidates=[required],
                )
        self.assertEqual(skipped["decision"], "skip_optional")
        self.assertIsNone(skipped["selected_question"])
        self.assertEqual(refused["status"], "fallback")
        self.assertEqual(refused["decision"], "fallback")

    def test_groq_generates_one_contextual_followup_when_no_required_check_remains(self):
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response",
                       return_value={"question": "Has the rash changed since it appeared?",
                                     "why": "Course can affect the next step."}):
                result = ai_reasoning.propose_next_question(
                    patient_context={"symptoms": [{"label": "rash", "status": "present"}]},
                    deterministic_candidates=[],
                    recent_conversation=["I have a rash."],
                )
        self.assertEqual(result["status"], "validated")
        self.assertEqual(result["decision"], "ask")
        self.assertEqual(result["selected_question"]["kind"], "ai_followup")
        self.assertEqual(result["selected_question"]["text"], "Has the rash changed since it appeared?")

    def test_generated_followup_rejects_medication_advice(self):
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response",
                       return_value={"question": "What medicine should I take?",
                                     "why": "It may help."}):
                result = ai_reasoning.propose_next_question(
                    patient_context={"symptoms": [{"label": "rash", "status": "present"}]},
                    deterministic_candidates=[],
                )
        self.assertEqual(result["status"], "fallback")
        self.assertIsNone(result["selected_question"])

    def test_assessment_is_rejected_when_api_returns_no_structured_object(self):
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "real-looking-key",
        }, clear=False):
            with patch("app.ai.ai_reasoning.generate_structured_response", return_value=None):
                result = ai_reasoning.assess_possible_conditions(
                    patient_context={"patient_reported": ["fever"]},
                    clinical_evidence={"approved_patterns": []},
                )
        self.assertEqual(result["provider"], "deterministic")
        self.assertEqual(result["status"], "fallback")


if __name__ == "__main__":
    unittest.main()
