"""Photo assessment: validation, metadata removal, safety filtering and nothing stored."""

import io
import os
import unittest
from unittest.mock import patch

from PIL import Image

from app.ai import photo
from app.main import app

ENABLED = {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit_test_value"}


def _photo(fmt="JPEG", size=(1600, 1200), **save):
    out = io.BytesIO()
    Image.new("RGB", size, (190, 120, 100)).save(out, fmt, **save)
    return out.getvalue()


class ImageUploadTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self.client = app.test_client()

    def send(self, data, name="rash.jpg", mime="image/jpeg", **form):
        return self.client.post("/image-analysis", data={"image": (io.BytesIO(data), name, mime), **form},
                                content_type="multipart/form-data")

    def assess(self, answer, **form):
        with patch.dict(os.environ, ENABLED), \
                patch("app.ai.groq_responder.generate_vision_response", return_value=answer) as model:
            return self.send(_photo(), **form), model

    def test_without_the_ai_model_the_photo_is_not_analyzed(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"}):
            response = self.send(_photo())
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["error"], "vision_model_unavailable")

    def test_mismatched_image_signature_is_rejected(self):
        response = self.send(b"not an image")
        self.assertEqual((response.status_code, response.get_json()["error"]), (415, "invalid_image"))

    def test_damaged_image_with_a_valid_signature_is_rejected(self):
        response = self.send(b"\xff\xd8\xffimage-data")
        self.assertEqual((response.status_code, response.get_json()["error"]), (415, "invalid_image"))

    def test_missing_image_is_rejected(self):
        response = self.client.post("/image-analysis", data={}, content_type="multipart/form-data")
        self.assertEqual((response.status_code, response.get_json()["error"]), (400, "missing_image"))

    def test_metadata_is_removed_and_the_photo_is_shrunk(self):
        exif = Image.Exif()
        exif[0x010F] = "SecretCameraOwner"
        source = _photo(exif=exif)
        self.assertIn(b"SecretCameraOwner", source)
        clean = photo.prepare(source, "image/jpeg")
        self.assertNotIn(b"SecretCameraOwner", clean)
        with Image.open(io.BytesIO(clean)) as image:
            self.assertEqual(max(image.size), 1024)

    def test_answer_joins_the_conversation_with_its_question(self):
        response, model = self.assess({"usable": True, "reply": "I can see a round red patch with a scaly edge. "
                                       "This can look like a fungal infection or eczema.",
                                       "question": "Is it itchy?", "urgency": "routine"}, message="what is this patch")
        text = response.get_json()["messages"][-1]["text"]
        self.assertIn("round red patch", text)
        self.assertIn("Is it itchy?", text)
        self.assertIn("not been clinically tested", text)
        self.assertEqual(model.call_args.args[1]["patient_text"], "what is this patch")
        with self.client.session_transaction() as session:
            self.assertEqual(session["open_consult"]["questions"], 1)

    def test_doses_and_certain_diagnoses_are_removed(self):
        response, _ = self.assess({"usable": True, "reply": "There is a red area on the arm. You definitely have "
                                   "cellulitis. Take 500 mg of amoxicillin.", "urgency": "urgent"})
        text = response.get_json()["messages"][-1]["text"]
        self.assertIn("red area on the arm", text)
        self.assertNotIn("definitely", text)
        self.assertNotIn("500", text)
        self.assertIn("see a doctor today", text)

    def test_emergency_words_are_answered_without_waiting_for_the_photo(self):
        response, model = self.assess({"reply": "unused"}, message="I have crushing chest pain right now")
        model.assert_not_called()
        self.assertIn("emergency", response.get_json()["messages"][-1]["text"].lower())

    def test_model_failure_is_reported(self):
        response, _ = self.assess(None)
        self.assertEqual((response.status_code, response.get_json()["error"]), (503, "vision_model_failed"))


if __name__ == "__main__":
    unittest.main()
