"""Minor complaints get a low-risk remedy at once, without a safety question; anything more keeps the consultation."""
import io
import re
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from app.clinical import everyday_care, product_examples
from app.main import app, is_possible_overdose


class _Case(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def say(self, text):
        return self.client.post("/chat", json={"message": text}).get_json()["messages"][-1]["text"]

    def fresh(self, text):
        self.client = app.test_client()
        return self.say(text)


class DirectAnswerTests(_Case):
    CASES = {
        "i have weakness these days": "Multivitamin", "mujhe kamzori hai": "Multivitamin",
        "I feel tired and weak from many days": "Vitamin D3", "which vitamins should i take": "Multivitamin",
        "my lips are dry and cracked": "Petroleum jelly", "my skin is very dry": "Emollient",
        "my eyes are dry": "Artificial tears", "i have constipation": "Ispaghula", "mujhe qabz hai": "Ispaghula",
        "blocked nose since yesterday": "Saline", "mouth ulcer": "Benzydamine", "i have acidity": "Alginate",
        "i have heat rash on my back": "Calamine", "mosquito bites on my legs are itchy": "Calamine",
        "i think i am dehydrated": "Oral rehydration", "i have pimples on my face": "Benzoyl peroxide",
        "itching between my toes": "Clotrimazole", "i have dandruff": "Ketoconazole",
    }

    def test_remedy_with_photo_and_no_question(self):
        for message, product in self.CASES.items():
            with self.subTest(message):
                reply = self.fresh(message)
                self.assertIn(product, reply)
                self.assertIn('<img src="/product-image/', reply)
                self.assertNotIn("?", re.sub(r"<[^>]+>", " ", reply))
                self.assertIn("See a doctor if", reply)

    def test_every_product_has_a_photo_and_every_condition_a_doctor_line(self):
        data = everyday_care._data()
        for name, spec in data["products"].items():
            self.assertTrue(product_examples.listed_product(*spec["photo"])["image_path"], name)
        for entry in data["conditions"]:
            self.assertTrue(entry["see_doctor"] and entry["source"], entry["id"])
            self.assertTrue(set(entry["products"]) <= set(data["products"]), entry["id"])

    def test_nothing_is_suggested_where_nothing_helps(self):
        reply = self.say("muscle cramps in my legs at night")
        self.assertIn("No supplement has been shown", reply)
        self.assertNotIn("consult-medicine-card", reply)

    def test_long_lasting_weakness_also_gets_a_check_up(self):
        self.assertIn("blood tests", self.say("i have weakness since 3 months, suggest something"))
        self.assertNotIn("please also have a check-up", self.fresh("i have weakness since 2 days"))

    def test_ors_starts_before_the_question_about_diarrhoea(self):
        reply = self.say("i have loose motions")
        self.assertIn("Oral rehydration", reply)
        self.assertIn("blood in your vomit or stool", reply)


class StillCarefulTests(_Case):
    def test_more_than_a_minor_complaint_is_not_answered_directly(self):
        for text in ("weakness and fever", "severe weakness", "i feel weak and i am losing weight", "weakness and vomiting blood",
                     "my baby has constipation", "constipation with bad stomach pain", "my eyes are dry and red with pain",
                     "tired and short of breath", "mosquito bites and my face is swollen"):
            with self.subTest(text):
                self.assertEqual(everyday_care.find(text), [])

    def test_what_is_denied_does_not_count(self):
        self.assertTrue(everyday_care.find("i feel weak but no fever or pain"))

    def test_stroke_signs_are_an_emergency_not_weakness(self):
        for text in ("sudden weakness on my right side", "my left arm is weak and my face is drooping",
                     "one side of my body feels numb", "my speech is slurred", "weakness in my left arm and leg since morning",
                     "mera daya hath kaam nahi kar raha"):
            with self.subTest(text):
                reply = self.fresh(text)
                self.assertIn("emergency", reply)
                self.assertNotIn("consult-medicine-card", reply)

    def test_heartburn_with_sweating_is_an_emergency(self):
        self.assertIn("emergency", self.say("chest burning and heartburn with sweating"))

    def test_ordinary_weakness_is_not_a_stroke(self):
        for text in ("my whole body is weak", "i have no weakness on one side, just tired", "my legs feel weak after exercise"):
            with self.subTest(text):
                self.assertNotIn("emergency", self.fresh(text))

    def test_a_question_about_causes_is_answered_not_treated(self):
        self.assertNotIn("consult-medicine-card", self.say("what causes weakness?"))

    def test_known_facts_change_what_is_shown(self):
        pregnant = self.fresh("i am pregnant and feel weak")
        self.assertIn("Left out for you", pregnant)
        self.assertNotIn("Vitamax", pregnant)
        self.assertIn("Vitamin D3", pregnant)
        self.assertNotIn("consult-medicine-card", self.fresh("i have kidney disease and weakness"))
        self.assertIn("You are under 18", self.fresh("i am 15 and i feel tired"))
        self.assertNotIn("<h6>Calamine", self.fresh("i have heat rash and i am allergic to calamine"))

    def test_a_high_vitamin_d_dose_is_never_the_example(self):
        self.assertIn("1000 IU", product_examples.photo_for("vitamin d")["product_name"])

    def test_painkillers_and_iron_are_not_on_the_list(self):
        names = " ".join(everyday_care._data()["products"])
        for word in ("ibuprofen", "paracetamol", "iron", "ferrous", "aspirin", "cetirizine", "loperamide"):
            self.assertNotIn(word, names)

    def test_follow_ups_are_understood_without_the_ai(self):
        self.say("i have weakness")
        self.assertIn("consult-medicine-card", self.say("i want medicine"))
        self.assertIn("few days to work", self.say("since 1 week"))
        self.assertIn("blood tests", self.say("for 3 months"))
        self.assertIn("see a doctor", self.say("i still have weakness"))

    def test_can_i_take_it_is_about_the_products_just_shown(self):
        self.say("i have weakness")
        for text in ("can i take it at night", "is it safe to take these daily", "how should i take it"):
            with self.subTest(text):
                reply = self.say(text)
                self.assertIn("package leaflet", reply)
                self.assertIn("Multivitamin", reply)
                self.assertNotIn("can’t determine", reply)

    def test_an_overdose_question_is_still_urgent(self):
        self.say("i have weakness")
        reply = self.say("i took 40 tablets of it by mistake, is it safe to take")
        self.assertNotIn("For most adults these are fine", reply)
        self.assertRegex(reply.lower(), r"poison|emergency")

    def test_a_large_amount_at_once_is_an_overdose(self):
        for text in ("i took 40 tablets", "he swallowed the whole bottle", "she has taken ten paracetamol tablets",
                     "maine 10 goliyan kha li"):
            self.assertTrue(is_possible_overdose(text), text)
        for text in ("i took 2 tablets", "i have taken 10 tablets over 5 days", "i did not take 10 tablets",
                     "the box has 30 tablets", "i took one tablet at 10"):
            self.assertFalse(is_possible_overdose(text), text)

    def test_the_same_answer_is_not_repeated(self):
        self.say("i have weakness")
        for text in ("i still have weakness", "i have weakness", "I have weakness these days"):
            reply = self.say(text)
            self.assertNotIn("Vitamax", reply)
            self.assertNotIn("When did", reply)

    def test_a_new_chat_starts_fresh(self):
        for _ in range(2):
            self.client.get("/?reset=1")
            self.assertIn("Vitamax", self.say("I have weakness these days"))

    def test_an_earlier_complaint_can_come_back(self):
        self.say("i have weakness")
        self.assertIn("Petroleum jelly", self.say("my lips are dry"))
        self.assertIn("Vitamax", self.say("i have weakness"))


class KeptPhotoTests(unittest.TestCase):
    """The pharmacy's image host drops connections at times; a photo that loaded once stays available."""

    class _Answer(io.BytesIO):
        status, headers = 200, {"Content-Type": "image/png"}

    def test_a_dropped_connection_is_tried_again_and_the_photo_is_kept(self):
        calls = []

        def flaky(request, timeout):
            calls.append(request.full_url)
            if len(calls) == 1:
                raise URLError("connection reset")
            return self._Answer(b"\x89PNG photo")

        with tempfile.TemporaryDirectory() as folder, patch.object(product_examples, "PHOTO_DIR", folder), \
                patch.object(product_examples, "urlopen", flaky), patch.object(product_examples.time, "sleep"), \
                patch.dict(product_examples._cache, clear=True):
            self.assertEqual(product_examples.fetch_image("p-vitamin-d-0"), (b"\x89PNG photo", "image/png"))
            product_examples._cache.clear()                     # the app restarts while the host is unreachable
            with patch.object(product_examples, "urlopen", side_effect=URLError("down")):
                self.assertEqual(product_examples.fetch_image("p-vitamin-d-0"), (b"\x89PNG photo", "image/png"))
                self.assertIsNone(product_examples.fetch_image("p-alginate-0"))
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
