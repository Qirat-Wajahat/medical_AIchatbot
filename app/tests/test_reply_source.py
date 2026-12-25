"""Each reply shows who wrote it, the Groq limit is announced, and asked-for medicine photos are shown."""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from app.ai import groq_responder, reply_source
from app.ai.groq_responder import guard
from app.clinical import product_examples
from app.main import _AI_RESULTS, _ASKS_FOR_PICTURE, _OWN_PICTURE, app

FIRST, SECOND, THIRD = groq_responder.model_chain()
OPEN = {"kind": "symptom", "urgency": "routine", "question": None,
        "reply": "This sounds like mild acne. A gel with adapalene, or a benzoyl peroxide gel, often helps over some weeks."}


class _Groq:
    """Stands in for Groq's HTTP API. ``limited`` models answer 429."""

    def __init__(self, limited=(), answer=OPEN, wait="600"):
        self.limited, self.answer, self.wait, self.asked = set(limited), answer, wait, []

    def __call__(self, request, timeout=None):
        body = json.loads(request.data)
        self.asked.append(body["model"])
        if body["model"] in self.limited:
            raise HTTPError(request.full_url, 429, "limit", {"Retry-After": self.wait}, io.BytesIO(b"{}"))
        content = json.dumps(self.answer)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class _Case(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        self.reset()
        self.addCleanup(self.reset)

    @staticmethod
    def reset():
        groq_responder.reset_models()
        guard.reset()
        _AI_RESULTS.clear()

    def groq(self, **kw):
        api = _Groq(**kw)
        for p in (patch.dict("os.environ", {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "gsk_unit"}),
                  patch("app.ai.groq_responder.urlopen", api)):
            p.start()
            self.addCleanup(p.stop)
        return api

    def say(self, message):
        self.data = self.client.post("/chat", json={"message": message}).get_json()
        return self.data["messages"][-1]


class ReplySourceTests(_Case):
    MESSAGE = "my elbow skin feels strange and bumpy"

    def test_the_first_model_is_named(self):
        self.groq()
        reply = self.say(self.MESSAGE)
        self.assertIn("mild acne", reply["text"])
        self.assertEqual(reply["source"]["label"], "Groq · GPT-OSS 120B")
        self.assertIsNone(self.data["ai_status"])

    def test_a_backup_model_is_named_and_announced(self):
        self.groq(limited=[FIRST])
        reply = self.say(self.MESSAGE)
        self.assertEqual(reply["source"]["label"], "Groq · Qwen 3.8 27B (backup)")
        self.assertEqual(self.data["ai_status"]["state"], "backup")
        self.assertIn("GPT-OSS 120B has reached its Groq limit", self.data["ai_status"]["text"])

    def test_limit_of_all_models_shows_the_local_template(self):
        self.groq(limited=[FIRST, SECOND, THIRD])
        for _ in range(2):              # the second message is not even sent to Groq
            reply = self.say(self.MESSAGE)
            self.assertEqual(reply["source"]["label"], "Local template · Groq limit reached")
        self.assertEqual(self.data["ai_status"]["state"], "limit")
        self.assertIn("All 3 Groq models have reached their limit", self.data["ai_status"]["text"])
        self.assertIn("in about 10 minutes", self.data["ai_status"]["text"])
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("Local template · Groq limit reached", page)
        self.assertIn("All 3 Groq models have reached their limit", page)

    def test_the_waiting_time_is_not_shortened_by_a_later_refusal(self):
        self.groq(limited=[FIRST, SECOND, THIRD])
        self.say(self.MESSAGE)
        self.say("I have a mild headache since yesterday")
        self.assertGreater(self.data["ai_status"]["seconds"], 500)

    def test_a_complaint_the_rules_do_not_know_survives_an_allergy_answer(self):
        self.groq()
        reply = self.say("I have pimples on my face since a week, no allergies")
        self.assertIn("mild acne", reply["text"])
        self.assertIn('<img src="/product-image/', self.say("can please provide the image of the tube")["text"])

    def test_a_filtered_reply_is_asked_for_again_and_medicines_still_appear(self):
        api = self.groq(answer={**OPEN, "reply": "I see, that can be bothersome. Is it itchy or painful?"})
        self.say(self.MESSAGE)
        api.answer = {"kind": "symptom", "urgency": "routine", "reply": "Apply ibuprofen twice daily.", "options": [
            {"condition": "Acne", "ingredient": "Adapalene", "brands": [], "form": "gel", "purpose": "Clears pores.",
             "prescription_only": False}]}
        with patch("app.clinical.condition_medicines.find", return_value=[]):       # an illness only the AI knows
            reply = self.say("what cream can I use")
        self.assertNotIn("ibuprofen", reply["text"])
        self.assertIn("Adapco Gel", reply["text"])
        self.assertIn("Groq · GPT-OSS 120B", reply["source"]["label"])

    def test_rules_only_replies_do_not_name_a_model(self):
        api = self.groq()
        self.assertEqual(self.say("hello")["source"]["label"], "Local template")
        self.assertEqual(self.say("I have crushing chest pain and cannot breathe")["source"]["label"], "Local template")
        self.assertEqual(api.asked, [])

    def test_groq_off_is_said(self):
        with patch.dict("os.environ", {"GROQ_LLM_ENABLED": "0"}):
            self.assertEqual(self.say("hello")["source"]["label"], "Local template · Groq is off")

    def test_a_rejected_answer_is_not_credited(self):
        self.groq(answer={"nonsense": True})
        self.assertNotIn("Groq ·", self.say(self.MESSAGE)["source"]["label"])

    def test_labels_survive_a_reload(self):
        self.groq()
        self.say(self.MESSAGE)
        self.assertIn("Groq · GPT-OSS 120B", self.client.get("/").get_data(as_text=True))

    def test_a_card_names_the_rules_and_the_model(self):
        with app.test_request_context():
            source = reply_source.describe(reply_source.with_card("groq:" + SECOND, [FIRST]))
        self.assertEqual(source["label"], "Groq · Qwen 3.8 27B + GPT-OSS 120B + local rules")
        self.assertEqual(reply_source.with_card("limit", []), "limit")


class MedicinePictureTests(_Case):
    def test_the_picture_of_the_medicine_just_named_is_shown(self):
        api = self.groq()
        self.say("my elbow skin feels strange and bumpy")
        asked = len(api.asked)
        reply = self.say("can please provide the image of the tube")
        self.assertIn('<img src="/product-image/', reply["text"])
        self.assertIn("Adapco", reply["text"])
        self.assertIn("Brevoxyl", reply["text"])
        self.assertIn("Example product sold in Pakistan", reply["text"])
        self.assertEqual(len(api.asked), asked)      # the photo comes from the catalogue, not from the model

    def test_a_named_medicine_is_shown_even_at_the_limit(self):
        self.groq(limited=[FIRST, SECOND, THIRD])
        self.assertIn('<img src="/product-image/', self.say("show me a picture of loratadine")["text"])

    def test_the_pregnancy_warning_and_the_form_are_kept(self):
        self.assertIn("Not for use in pregnancy", self.say("show me a picture of adapalene gel")["text"])
        drops = self.say("show me a picture of ciprofloxacin eye drops")["text"]
        self.assertNotIn("Novidat", drops)          # Novidat is the tablet

    def test_a_vague_request_asks_which_medicine(self):
        self.assertIn("Which medicine", self.say("show me the image of the tube")["text"])

    def test_what_counts_as_asking(self):
        for text in ("can please provide the image of the tube", "show me the photo", "dawai ki tasveer dikhao",
                     "medicine image", "send pictures of the cream"):
            self.assertTrue(_ASKS_FOR_PICTURE.search(text) and not _OWN_PICTURE.search(text), text)
        for text in ("I sent a photo of my arm", "here is my picture", "what do you see in this image"):
            self.assertFalse(_ASKS_FOR_PICTURE.search(text) and not _OWN_PICTURE.search(text), text)

    def test_an_emergency_comes_before_a_picture(self):
        reply = self.say("I have crushing chest pain and cannot breathe, show me a picture of aspirin")
        self.assertNotIn("<img", reply["text"])

    def test_every_listed_photo_exists_in_the_catalogue(self):
        medicines, _names, rows = product_examples._photo_index()
        self.assertGreater(len(medicines), 50)
        for name, entry in medicines.items():
            for product in entry["products"]:
                if "image" in product:
                    self.assertIn(product["country"], ("Pakistan", "United States"), name)
                    self.assertTrue(product["page"].startswith("https://"), name)
                else:
                    self.assertIn(product["product"], rows, name)
            self.assertIsNotNone(product_examples.photo_for(name), name)

    def test_every_listed_medicine_is_shown_when_asked_for_by_name(self):
        from app.main import _reply_with_pictures, _get_chat_history
        for name in product_examples.medicines_with_photos():
            with self.subTest(name), app.test_request_context():
                self.assertTrue(_reply_with_pictures(f"show me a picture of {name}"))
                self.assertIn('<img src="/product-image/', _get_chat_history()[-1]["text"])

    def test_a_medicine_without_a_photo_gets_a_web_search_link(self):
        text = self.say("show me a picture of hyoscine")["text"]
        self.assertIn("no verified photo of Hyoscine", text)
        self.assertIn("tbm=isch", text)

    def test_a_us_pack_is_labelled(self):
        text = self.say("show me a picture of bisacodyl")["text"]
        self.assertIn("United States", text)
        self.assertNotIn("sold in Pakistan", text)

    def test_only_listed_hosts_and_the_front_panel_are_served(self):
        from PIL import Image
        drawing = io.BytesIO()
        Image.new("RGB", (1000, 400), "white").save(drawing, "PNG")

        class Answer(io.BytesIO):
            status, headers = 200, {"Content-Type": "image/png"}
        slug = product_examples.photo_for("bisacodyl")["slug"]
        with patch.dict(product_examples._cache, clear=True):
            data, kind = product_examples.fetch_image(slug, opener=lambda request, timeout: Answer(drawing.getvalue()))
        self.assertEqual(kind, "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(data)).size, (375, 376))
        with patch("app.clinical.product_examples._photo_hosts", return_value=set()):
            self.assertIsNone(product_examples.photo_for("bisacodyl")["image_path"])
        self.assertIsNone(product_examples.example_by_slug("p-bisacodyl-9"))

    def test_the_wrong_product_is_never_shown(self):
        self.assertIsNone(product_examples.photo_for("Adapalene and benzoyl peroxide", "gel"))
        self.assertIsNone(product_examples.photo_for("Ciprofloxacin", "drops"))     # the pack is tablets
        self.assertIn("Lotrix", product_examples.photo_for("Permethrin", "cream")["product_name"])   # not Scabion
        self.assertIsNone(product_examples.photo_for("Isotretinoin", "gel"))        # the pack is capsules
        self.assertIsNone(product_examples.photo_for("Simethicone", "tablets"))     # the pack is baby drops
        self.assertIsNone(product_examples.photo_for("Hyoscine"))                   # only sold here with paracetamol
        self.assertIn("Exocin", product_examples.photo_for("Ofloxacin", "drops")["product_name"])
        self.assertIn("Green Guard", product_examples.photo_for("Artificial tears (carboxymethylcellulose)")["product_name"])
        self.assertIn("Lamisil", product_examples.photo_for("Terbinafine", "tablets")["product_name"])


if __name__ == "__main__":
    unittest.main()
