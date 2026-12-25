"""Medicine cards: only medicines that fit the problem, with the pack's own adult dose."""
import json
import os
import unittest
from unittest.mock import patch

from app import ROOT_DIR, main
from app.clinical import clinical_knowledge, consultation, consultation_report, everyday_care, medicine_fit, pack_dose, \
    product_examples
from app.conversation import patient_profile

TOOTHACHE = "mara Tooth ma dard h; it starts pain since last night and i will rate it 7"
PHARMACIST = "Ask a pharmacist. I give a personal dose only from a clinician-approved protocol."


def option(ingredient, condition="Toothache", purpose=""):
    return {"ingredient": ingredient, "condition": condition, "purpose": purpose, "brands": [], "form": None,
            "prescription_only": False}


def cards(options, told=TOOTHACHE, profile=None):
    profile = profile or patient_profile.new_profile()
    plan = {"medicines": [], "emergency": False}
    consultation.add_ai_medicines(plan, {"status": "validated", "options": options}, profile, [], told=told)
    return [m["name"] for m in plan["medicines"]], consultation_report.render_medicine_information(profile, plan)


class RelevanceTests(unittest.TestCase):
    def test_no_cough_medicine_for_a_toothache(self):
        names, html = cards([
            option("Paracetamol", purpose="Relieves pain."),
            option("Dextromethorphan", purpose="Not indicated for tooth pain, listed for schema completion error check.")])
        self.assertEqual(names, ["Paracetamol (acetaminophen)"])
        self.assertNotIn("Cough", html)

    def test_a_medicine_for_another_problem_is_dropped(self):
        for name in ("Dextromethorphan", "Cetirizine", "Omeprazole", "Loperamide", "Clotrimazole", "Xylometazoline",
                     "Artificial tears"):
            self.assertFalse(medicine_fit.fits(option(name), TOOTHACHE), name)
        # The model may not assume a cough the patient never mentioned.
        self.assertFalse(medicine_fit.fits(option("Dextromethorphan", "Cough and cold"), TOOTHACHE))

    def test_a_medicine_that_fits_stays(self):
        for name, condition, told in (
                ("Ibuprofen", "Toothache", TOOTHACHE), ("Paracetamol", "Fever", "bukhar"),
                ("Dextromethorphan", "Dry cough", "I have no fever but a dry cough"),
                ("Cetirizine", "Urticaria", "itchy skin"), ("Omeprazole", "Acid reflux", "burning after food"),
                ("Loperamide", "Diarrhoea", "loose motions"), ("Chlorhexidine", "Gum infection", TOOTHACHE),
                ("Clotrimazole", "Ringworm", "round itchy patch"), ("Hyoscine butylbromide", "Period pain", "cramps")):
            self.assertTrue(medicine_fit.fits(option(name, condition), told), name)

    def test_an_advice_in_the_purpose_is_not_a_misfit(self):
        self.assertTrue(medicine_fit.fits(option("Ibuprofen", purpose="Relieves pain. Not suitable for children."), TOOTHACHE))
        self.assertFalse(medicine_fit.fits(option("Ibuprofen", purpose="Not suitable for this problem."), TOOTHACHE))


class PackDoseTests(unittest.TestCase):
    def card(self, name="Paracetamol", profile=None, told=TOOTHACHE):
        return cards([option(name)], told, profile)[1]

    def test_the_card_shows_the_pack_dose_and_who_to_ask(self):
        html = self.card()
        self.assertIn("Usual pack dose (adults, 500 mg tablets)", html)
        self.assertIn("No more than 8 tablets in 24 hours", html)
        self.assertIn("If your pack says something else, follow your pack.", html)
        self.assertIn(PHARMACIST, html)

    def test_no_pack_dose_when_it_may_not_apply(self):
        young = {**patient_profile.new_profile(), "age": 12}
        pregnant = {**patient_profile.new_profile(), "pregnancy": "pregnant"}
        for profile, told in ((young, "toothache"), (pregnant, "toothache"), (None, "my son has a toothache"),
                              (None, "toothache, and I have liver disease"), (None, "I am 15 and my tooth hurts"),
                              (None, "toothache and i am pregnant")):
            html = self.card(profile=profile, told=told)
            self.assertNotIn("Usual pack dose", html, told)
            self.assertIn(PHARMACIST, html, told)

    def test_a_denied_condition_keeps_the_pack_dose(self):
        self.assertIn("Usual pack dose", self.card(told="toothache, I do not have liver disease"))

    def test_a_medicine_without_a_checked_dose_points_to_the_leaflet(self):
        html = self.card("Naproxen")
        self.assertNotIn("Usual pack dose", html)
        self.assertIn("follow the package leaflet. " + PHARMACIST, html)

    def test_the_dose_belongs_to_the_pack_in_the_photo(self):
        profile = patient_profile.new_profile()
        self.assertIsNone(pack_dose.for_card("paracetamol", "option", profile, "", "Calpol 120 mg/5 ml suspension"))
        self.assertIsNone(pack_dose.for_card("ibuprofen", "option", profile, "", "Brufen 400mg tablets"))
        self.assertIsNone(pack_dose.for_card("paracetamol + caffeine", "option", profile))

    def test_prescription_medicines_have_no_pack_dose(self):
        with open(os.path.join(ROOT_DIR, "data", "clinical", "pack_doses.json"), encoding="utf-8") as handle:
            doses = json.load(handle)["doses"]
        for name, entry in doses.items():
            self.assertTrue(entry["dose"] and entry["source"], name)
            known = (clinical_knowledge.medicines()["ingredients"]).get(name) or {}
            self.assertFalse(known.get("prescription_only"), name)

    def test_everyday_products_show_it_too(self):
        found = everyday_care.products_for(["vitamin d", "petroleum jelly"], "i feel weak", patient_profile.new_profile())[0]
        html = consultation_report.render_everyday_products(found)
        self.assertIn("1 tablet a day", html)
        self.assertEqual(html.count(PHARMACIST), 2)

    def test_the_example_products_match_their_dose(self):
        for name in ("paracetamol", "ibuprofen", "cetirizine"):
            product = product_examples.example_for(name)["product_name"]
            self.assertIsNotNone(pack_dose.for_card(name, "option", patient_profile.new_profile(), "", product), name)


class AiLedChatTests(unittest.TestCase):
    def medicines(self, *said):
        answer = {"status": "validated", "provider": "groq", "options": [option("Paracetamol"), option("Ibuprofen")]}
        history = [{"role": "user", "text": text} for text in said[:-1]]
        with main.app.test_request_context(), patch.object(main.ai_reasoning, "suggest_medicines", return_value=answer), \
                patch.object(main, "_get_chat_history", return_value=history):
            return main._open_consult_medicines(said[-1])

    def test_what_was_said_in_the_chat_reaches_the_safety_checks(self):
        html = self.medicines("my tooth hurts", "i am allergic to ibuprofen")
        self.assertIn("you reported an allergy to ibuprofen", html)
        self.assertNotIn("200 mg tablets", html)
        html = self.medicines("my tooth hurts", "no allergies")
        self.assertNotIn("Your allergy status is not confirmed", html)
        self.assertIn("200 mg tablets", html)

    def test_a_reported_condition_removes_the_pack_dose(self):
        self.assertNotIn("Usual pack dose", self.medicines("my tooth hurts", "i have kidney disease"))


if __name__ == "__main__":
    unittest.main()
