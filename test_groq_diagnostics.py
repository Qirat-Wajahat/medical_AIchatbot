import json
import logging
import os
import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError
from email.message import Message

from services import groq_responder


class GroqDiagnosticTests(unittest.TestCase):
    def setUp(self):
        groq_responder.guard.reset()

    def tearDown(self):
        groq_responder.guard.reset()

    def test_request_identifies_the_client_without_changing_auth_format(self):
        headers = groq_responder._request_headers("synthetic-test-key")
        self.assertEqual(headers["Authorization"], "Bearer synthetic-test-key")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertIn("AnnaBalla", headers["User-Agent"])

    def test_logged_endpoint_excludes_url_credentials_and_query(self):
        endpoint = groq_responder._safe_endpoint(
            "https://user:password@api.groq.com/openai/v1/chat/completions?token=secret"
        )
        self.assertEqual(endpoint, "https://api.groq.com/openai/v1/chat/completions")

    def test_403_is_logged_as_access_refusal_without_echoing_patient_content(self):
        secret = "synthetic-test-key"
        patient_text = "synthetic patient phrase"
        body = json.dumps({
            "error": {
                "message": patient_text,
                "type": "access_error",
                "code": "forbidden",
            }
        }).encode()
        headers = Message()
        headers["x-request-id"] = "req-safe-test"
        error = HTTPError("https://api.groq.com/openai/v1/chat/completions",
                          403, "Forbidden", headers, BytesIO(body))
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": secret,
            "GROQ_MODEL": "openai/gpt-oss-120b",
            "GROQ_MAX_RETRIES": "3",
        }):
            with self.assertLogs("services.groq_responder", level=logging.WARNING) as captured:
                with patch("services.groq_responder.urlopen", side_effect=error) as urlopen:
                    result = groq_responder.generate_structured_response(
                        "A harmless synthetic prompt.",
                        {"text": patient_text},
                    )
        self.assertIsNone(result)
        urlopen.assert_called_once()
        log_output = "\n".join(captured.output)
        self.assertIn("status=403", log_output)
        self.assertIn("permission/access refusal", log_output)
        self.assertIn("req-safe-test", log_output)
        self.assertNotIn(secret, log_output)
        self.assertNotIn(patient_text, log_output)

    def test_http_statuses_have_distinct_categories(self):
        self.assertEqual(groq_responder._http_error_category(401), "authentication failure")
        self.assertEqual(groq_responder._http_error_category(403), "permission/access refusal")
        self.assertEqual(groq_responder._http_error_category(404), "endpoint/resource not found")
        self.assertEqual(groq_responder._http_error_category(429), "rate limit or quota restriction")
        self.assertEqual(groq_responder._http_error_category(503), "Groq server-side failure")


if __name__ == "__main__":
    unittest.main()
