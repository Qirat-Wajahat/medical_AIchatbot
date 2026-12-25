"""A patient with a minor complaint who asks for a medicine gets it quickly, with photos, and typing mistakes are
understood. Built from a real conversation: hand pain, "there is a pen in my hand", "just recommand medicines"."""
import re
import unittest
from unittest.mock import patch

from app.ai import ai_reasoning
from app.conversation import symptom_tracker
from app.conversation.intent_classifier import fix_pain_typos, normalize
from app.main import _photos_of_named_medicines, _wants_medicine, app


def _text(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


class TypingMistakeTests(unittest.TestCase):
    def test_ordinary_words_do_not_become_symptoms(self):
        for word in ("redness", "ever", "thing", "treating", "reaching", "because", "forever", "plain", "injection",
                     "case", "retired"):
            with self.subTest(word):
                self.assertEqual(normalize(word), word)
        text = normalize("There is no swelling, redness or difficulty in moving fingers.")
        self.assertNotIn("fatigue", [m.key for m in symptom_tracker.find_mentions(text)])

    def test_real_misspellings_are_still_corrected(self):
        self.assertEqual(normalize("fevr, hedache and vomitting"), "fever, headache and vomiting")

    def test_pen_means_pain_next_to_a_body_part(self):
        self.assertEqual(fix_pain_typos("There is a pen in my hand."), "There is a pain in my hand.")
        self.assertEqual(fix_pain_typos("I have back pen"), "I have back pain")
        self.assertEqual(fix_pain_typos("pan in my right leg"), "pain in my right leg")

    def test_a_real_pen_stays_a_pen(self):
        for text in ("It hurts when holding a pen in my hand", "a pen is stuck in my ear",
                     "I use an insulin pen in my stomach", "I burned my hand on a hot pan"):
            with self.subTest(text):
                self.assertEqual(fix_pain_typos(text), text)


class MedicineRequestTests(unittest.TestCase):
    def test_requests(self):
        for text in ("i want medicine", "no and no allergiers just recommand medicines", "give me something for the pain",
                     "dawai batao", "medicine please", "which tablet should i take"):
            with self.subTest(text):
                self.assertTrue(_wants_medicine(text))

    def test_not_requests(self):
        for text in ("I haven't taken any medicine", "no medicine, no allergies", "I don't want medicine",
                     "I am taking medicine for blood pressure", "what are the side effects of these tablets"):
            with self.subTest(text):
                self.assertFalse(_wants_medicine(text))


class HandPainConversationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.asked = []

    def _physician(self, message, history, facts, *, check=None, own_questions_left=0, wants_medicine=False, **_):
        """A model that always wants to ask one more question, as in the real conversation."""
        self.asked.append((message, own_questions_left, wants_medicine))
        question = check
        if own_questions_left > 0:
            question = ai_reasoning._own_question(f"Tell me more, part {len(self.asked)}?")
        return {"provider": "groq", "capability": "physician_turn", "status": "validated", "groq_outcome": "ok",
                "reply": "An over-the-counter painkiller like ibuprofen could help.", "selected_question": question,
                "decision": "assess" if question is None else "ask_check", "model": "openai/gpt-oss-120b"}

    def say(self, message):
        medicines = {"status": "validated", "options": [
            {"condition": "Muscle strain", "ingredient": "ibuprofen", "brands": [], "form": "tablets",
             "purpose": "eases pain", "prescription_only": False}]}
        with patch.object(ai_reasoning, "physician_mode", return_value=True), \
                patch.object(ai_reasoning, "physician_turn", side_effect=self._physician), \
                patch.object(ai_reasoning, "suggest_medicines", return_value=medicines):
            return self.client.post("/chat", json={"message": message}).get_json()["messages"][-1]["text"]

    def test_medicine_with_a_photo_after_one_question(self):
        first = self.say("I have pain in my right hand since yesterday. what medicine did i take.")
        self.assertIn("allergies", first)
        self.assertNotIn("Tell me more", first)
        second = self.say("no and no allergiers just recommand medicines")
        self.assertIn("consult-medicine-card", second)
        self.assertIn('<img src="/product-image/', second)
        self.assertTrue(all(left == 0 and wants for _m, left, wants in self.asked))

    def test_the_reported_conversation(self):
        self.say("I have pain in my right hand since yesterday.")
        self.say("There is a pen in my hand. There is no swelling, redness or difficulty in moving fingers. "
                 "And I am 22 years old.")
        self.assertIn("There is a pain in my hand", self.asked[-1][0])
        reply = self.say("i want medicine")
        self.assertNotIn("tiredness", _text(reply))
        self.assertIn("allergies", reply)
        card = self.say("no and no allergiers just recommand medicines")
        self.assertIn("consult-medicine-card", card)
        self.assertNotIn("not confirmed", card)

    def test_the_safety_question_is_not_repeated_to_someone_waiting(self):
        self.assertIn("allergies", self.say("I have pain in my right hand since yesterday, give me medicine"))
        card = self.say("i want medicine")
        self.assertIn('<img src="/product-image/', card)
        self.assertIn("Your allergy status is not confirmed", card)
        self.assertNotIn("Have you taken", self.say("ok thanks"))

    def test_an_allergy_still_rules_a_medicine_out(self):
        self.say("I have pain in my right hand since yesterday, give me medicine")
        card = self.say("no medicine yet, but I am allergic to ibuprofen")
        self.assertIn("you reported an allergy to ibuprofen", card)

    def test_warning_signs_are_still_asked_first(self):
        reply = self.say("I have a bad headache since yesterday, give me medicine")
        self.assertIn("stiff neck", reply)
        self.assertNotIn("consult-medicine-card", reply)

    def test_the_chat_shows_what_the_patient_typed(self):
        self.say("There is a pen in my hand")
        with self.client.session_transaction() as state:
            self.assertIn("pen", str([m["text"] for m in state["chat_history"] if m["role"] == "user"]))

    def test_a_medicine_named_in_a_reply_comes_with_its_photo_once(self):
        first = self.say("My right hand hurts since yesterday.")
        self.assertEqual(first.count('<img src="/product-image/'), 1)
        self.assertNotIn('<img src="/product-image/', self.say("It aches when I write."))

    def test_no_photo_for_a_medicine_the_patient_must_avoid(self):
        with app.test_request_context():
            self.assertIn("/product-image/", _photos_of_named_medicines("Paracetamol may ease the pain."))
            self.assertEqual(_photos_of_named_medicines("Please avoid ibuprofen for now."), "")
        self.say("My right hand hurts since yesterday. I am allergic to ibuprofen.")
        self.assertNotIn('<img src="/product-image/', self.say("It aches when I write."))

    def test_without_groq_the_request_is_also_quick(self):
        with patch.object(ai_reasoning, "physician_mode", return_value=False), \
                patch.object(ai_reasoning, "reasoning_available", return_value=True):
            def say(text):
                return self.client.post("/chat", json={"message": text}).get_json()["messages"][-1]["text"]
            self.assertIn("When did your hand pain start, have you taken any medicine", say(
                "my hand hurts, give me medicine"))
            with patch.object(ai_reasoning, "suggest_medicines", return_value={"status": "unavailable"}):
                card = say("since yesterday, no medicine and no allergies")
            self.assertIn("Here is my assessment", card)
            self.assertIn("strain", card)
            self.assertGreaterEqual(card.count('<img src="/product-image/'), 2)      # from the local care rules
        with self.client.session_transaction() as state:
            entry = state["symptom_record"]["symptoms"]["limb or joint pain"]
        self.assertTrue(entry.get("onset"))


if __name__ == "__main__":
    unittest.main()
