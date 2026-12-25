"""Encrypted sessions, redaction, request limits and response headers."""

import json
import unittest
from unittest.mock import patch

from app.ai import groq_responder
from app.main import app
from app.server import privacy
from app.server.rate_limit import RateLimiter


class SessionTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self.serializer = app.session_interface.get_signing_serializer(app)

    def test_cookie_does_not_reveal_the_conversation(self):
        import base64
        import zlib
        client = app.test_client()
        client.post("/chat", json={"message": "I have burning when I pee since yesterday"})
        token = client.get_cookie("session").value
        self.assertIn("burning", json.dumps(self.serializer.loads(token)))
        raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        self.assertNotIn(b"burning", raw)
        for start in range(0, 40):                      # nor as a readable zlib stream
            with self.assertRaises(zlib.error):
                zlib.decompress(raw[start:])

    def test_changed_or_foreign_cookie_is_ignored(self):
        client = app.test_client()
        client.post("/chat", json={"message": "I have a cough"})
        token = client.get_cookie("session").value
        client.set_cookie("session", token[:-6] + "AAAAAA")
        with client.session_transaction() as session:
            self.assertNotIn("symptom_record", session)

    def test_reset_clears_every_part_of_the_conversation(self):
        client = app.test_client()
        with client.session_transaction() as session:
            session["open_consult"] = {"questions": 1, "turns": 1}
            session["ai_reasoning_trace"] = {"x": 1}
        client.get("/?reset=1")
        with client.session_transaction() as session:
            self.assertNotIn("open_consult", session)
            self.assertNotIn("ai_reasoning_trace", session)


class RedactionTests(unittest.TestCase):
    def test_identifiers_are_removed_and_symptoms_kept(self):
        text = privacy.redact("My name is Rabia Noor and I have fever of 38.5 for 3 days. Call 0300-1234567, "
                              "cnic 35202-1234567-1, rabia.noor@example.com")
        for secret in ("Rabia", "Noor", "1234567", "example.com"):
            self.assertNotIn(secret, text)
        self.assertIn("I have fever of 38.5 for 3 days", text)

    def test_lowercase_name_does_not_swallow_the_complaint(self):
        self.assertEqual(privacy.redact("my name is ali fever since monday"),
                         "my name is [name] fever since monday")

    def test_requests_to_the_ai_provider_are_redacted(self):
        sent = {}

        def capture(messages, **_):
            sent["body"] = json.dumps(messages)
            return {"ok": True}
        with patch.dict("os.environ", {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit_test_value"}), \
                patch("app.ai.groq_responder._complete_json", side_effect=capture), app.test_request_context():
            from flask import session
            session["user_name"] = "Hassan Khan"
            groq_responder.generate_structured_response("json", {"m": "Hassan here, email h@x.com, I cough"})
        self.assertNotIn("Hassan", sent["body"])
        self.assertNotIn("h@x.com", sent["body"])
        self.assertIn("I cough", sent["body"])


class RequestProtectionTests(unittest.TestCase):
    def test_limit_is_per_client_and_recovers(self):
        limiter = RateLimiter(2)
        self.assertEqual([limiter.allow("a", t) for t in (0, 1, 2)], [True, True, False])
        self.assertTrue(limiter.allow("b", 2))
        self.assertTrue(limiter.allow("a", 61))

    def test_pages_are_not_cached_or_framed(self):
        response = app.test_client().get("/")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])
        self.assertIn("HttpOnly", response.headers["Set-Cookie"])


if __name__ == "__main__":
    unittest.main()
