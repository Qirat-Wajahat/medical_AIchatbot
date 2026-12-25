"""The wider emergency phrases, the trained detector behind them, the retrained models, and the new message box."""
import os
import re
import unittest
from unittest import mock

os.environ.setdefault("GROQ_LLM_ENABLED", "0")
os.environ.setdefault("FLASK_SECRET_KEY", "test-secret-key")

from app.ai import emergency_model, symptom_model
from app.main import app
from app.training import chat_data
from app.training.evaluate_models import _ALARM, complaint_ranking


def plain(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


class Chat(unittest.TestCase):
    def setUp(self):
        for name, value in (("GROQ_LLM_ENABLED", "0"), ("ANNA_RATE_LIMIT", "0")):
            patch = mock.patch.dict(os.environ, {name: value})
            patch.start()
            self.addCleanup(patch.stop)
        self.client = app.test_client()

    def say(self, text, client=None):
        return plain((client or self.client).post("/chat", json={"message": text}).get_json()["messages"][-1]["text"])


class DetectionTests(Chat):
    def share(self, split, label):
        rows = [r for r in chat_data.read("evaluation", "emergencies.json")["rows"] if r["split"] == split and r["label"] == label]
        return [r["text"] for r in rows if _ALARM.search(self.say(r["text"], app.test_client()))], len(rows)

    def test_most_emergencies_are_caught(self):
        for split, least in (("tuning", 0.94), ("final", 0.82)):
            caught, total = self.share(split, "emergency")
            self.assertGreaterEqual(len(caught) / total, least, split)

    def test_ordinary_messages_stay_calm(self):
        for split in ("tuning", "final"):
            alarms, _total = self.share(split, "not_emergency")
            self.assertLessEqual(len(alarms), 1, alarms)

    def test_detector_leaves_everyday_complaints_alone(self):
        texts = [r["text"] for r in chat_data.read("evaluation", "chat_complaints.json")["rows"]]
        texts += ["im saying there a pain in my hand", "my skin is very dry", "i have weakness these days",
                  "My mother is allergic to penicillin", "mera sar dard hai"]
        self.assertEqual([t for t in texts if emergency_model.looks_urgent(t)], [])

    def test_wording_the_rules_do_not_know(self):
        self.assertTrue(emergency_model.looks_urgent("he turned grey and stopped answering me"))

    def test_app_works_without_the_model_file(self):
        with mock.patch.object(emergency_model, "_load", return_value=None):
            self.assertFalse(emergency_model.looks_urgent("he turned grey and stopped answering me"))
            self.assertIn("emergency", self.say("my baby is not breathing"))


class QuestionTests(Chat):
    def ask(self):
        with mock.patch.object(emergency_model, "looks_urgent", return_value=True):
            return self.say("my skin is very dry")

    def test_asks_and_gives_the_number_at_once(self):
        reply = self.ask()
        self.assertIn("This could be an emergency", reply)
        self.assertIn("1122", reply)

    def test_yes_gives_the_emergency_number(self):
        self.ask()
        self.assertIn("call your local emergency number now", self.say("yes"))

    def test_no_continues_with_the_first_message(self):
        for answer in ("no", "nahi", "not urgent"):
            self.client = app.test_client()
            self.ask()
            with mock.patch.object(emergency_model, "looks_urgent", return_value=True):
                reply = self.say(answer)
            self.assertIn("Emollient", reply, answer)


class RetrainedModelTests(unittest.TestCase):
    def test_chat_wording(self):
        rows = chat_data.read("evaluation", "chat_complaints.json")["rows"]
        right = sum(complaint_ranking(r["text"])[0][0] == r["label"] for r in rows)
        self.assertGreaterEqual(right / len(rows), 0.85)

    def test_wheeze_is_known(self):
        names = [m["condition"] for m in symptom_model.classify_complaint("coughing and wheezing at night, hard to get air in")]
        self.assertTrue(not names or "bronchial asthma" in names)
        self.assertIn("wheezing", symptom_model._load("complaint_model.json")["terms"])

    def test_no_test_message_is_in_the_practice_messages(self):
        practice = {r["text"].lower() for r in chat_data.complaints() + chat_data.emergencies()}
        for name in ("chat_complaints.json", "emergencies.json"):
            self.assertEqual([r["text"] for r in chat_data.read("evaluation", name)["rows"] if r["text"].lower() in practice], [])


class MessageBoxTests(unittest.TestCase):
    def test_page_has_the_animated_message_box(self):
        client = app.test_client()
        page = client.get("/").get_data(as_text=True)
        for part in ('class="composer-dock"', 'id="anna-peek"', "pulse-line", "playful.js", 'for="chat-input"', "tel:1122"):
            self.assertIn(part, page)
        script = client.get("/static/js/playful.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("prefers-reduced-motion", script.get_data(as_text=True))
        script.close()


if __name__ == "__main__":
    unittest.main()
