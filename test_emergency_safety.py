"""Emergency turns must be answered locally and must never wait for Groq."""

import html
import os
import time
import unittest
from unittest.mock import patch

from app_flask import app


EMERGENCY_TEXT = "emergency care"


def _slow_urlopen(*_args, **_kwargs):
    # If the app ever reached the network on an emergency turn, the test would
    # both record the call and take several seconds.
    time.sleep(3)
    raise TimeoutError()


class EmergencyBypassesGroqTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "test-key-not-real",
        })
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def _post(self, client, message):
        response = client.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        return html.unescape(response.get_json()["messages"][-1]["text"])

    def test_confirmed_emergency_does_not_call_groq(self):
        with patch("app_flask.generate_conversational_response") as groq:
            with app.test_client() as client:
                text = self._post(client, "I have severe chest pain and trouble breathing")
        groq.assert_not_called()
        self.assertIn(EMERGENCY_TEXT, text.lower())
        self.assertNotIn("medicine-grid", text)

    def test_suspected_emergency_does_not_call_groq(self):
        with patch("app_flask.generate_conversational_response") as groq:
            with app.test_client() as client:
                text = self._post(client, "I think I might have chest pain")
        groq.assert_not_called()
        self.assertIn("seek emergency care immediately", text.lower())

    def test_emergency_after_normal_turn_does_not_call_groq(self):
        with patch("app_flask.generate_conversational_response", return_value="") as groq:
            with app.test_client() as client:
                self._post(client, "I have a cough since yesterday")
                calls_before = groq.call_count
                text = self._post(client, "Now I also have trouble breathing")
        self.assertEqual(groq.call_count, calls_before)
        self.assertIn(EMERGENCY_TEXT, text.lower())

    def test_emergency_is_not_delayed_by_a_slow_groq_api(self):
        with patch("services.groq_responder.urlopen", side_effect=_slow_urlopen) as urlopen:
            with app.test_client() as client:
                started = time.perf_counter()
                text = self._post(client, "I have severe chest pain and trouble breathing")
                elapsed = time.perf_counter() - started
        urlopen.assert_not_called()
        self.assertLess(elapsed, 1.0)
        self.assertIn(EMERGENCY_TEXT, text.lower())

    def test_non_emergency_turn_still_uses_groq(self):
        # Control: the gate is specific to emergencies, not a global Groq switch-off.
        with patch(
            "app_flask.generate_conversational_response",
            return_value="Thanks for telling me about the cough.",
        ) as groq:
            with app.test_client() as client:
                text = self._post(client, "I have a cough and runny nose")
        groq.assert_called_once()
        self.assertIn("Thanks for telling me about the cough.", text)
        # The app still asks its own question after Groq's wording. For a multi-symptom
        # opening that is the listening invitation; the red-flag question follows it
        # (see test_consultation.ListeningTests).
        self.assertIn("anything else you'd like to tell me", text)

    def test_overdose_is_answered_locally(self):
        with patch("app_flask.generate_conversational_response") as groq:
            with app.test_client() as client:
                text = self._post(client, "I accidentally took extra tablets of paracetamol")
        groq.assert_not_called()
        self.assertIn("poison center", text.lower())

    def test_groq_cannot_replace_emergency_instruction(self):
        from app_flask import _add_groq_response, analyze_symptoms as app_analyze
        analysis = app_analyze("I have severe chest pain and trouble breathing")
        with patch(
            "app_flask.generate_conversational_response",
            return_value="It is probably nothing serious.",
        ) as groq:
            result = _add_groq_response(analysis, [])
        groq.assert_not_called()
        self.assertEqual(result["bot_message"], analysis["bot_message"])


if __name__ == "__main__":
    unittest.main()
