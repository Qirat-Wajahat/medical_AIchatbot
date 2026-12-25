"""The medicine follows the illness: paracetamol and ibuprofen are not the answer to everything."""
import unittest
from unittest.mock import patch

from app import main
from app.ai import ai_reasoning
from app.clinical import condition_medicines, consultation, medicine_fit
from app.conversation import patient_profile, symptom_tracker

PAINKILLERS = {"paracetamol", "ibuprofen"}


def names(told, profile=None):
    entries = condition_medicines.find(told)
    return [o["ingredient"].lower() for o in condition_medicines.options_for(entries, told, profile or patient_profile.new_profile())]


def shown(told, profile=None, start=()):
    plan = {"medicines": [dict(m) for m in start], "emergency": False}
    consultation.add_guide_medicines(plan, condition_medicines.find(told), profile or patient_profile.new_profile(), [], told)
    return plan["medicines"]


class GuideTests(unittest.TestCase):
    def test_each_illness_gets_its_own_medicine_first(self):
        for told, first in {
                "I have a round itchy ring rash on my arm": "clotrimazole", "itchy hives all over": "cetirizine",
                "I have a dry cough": "dextromethorphan", "cough with phlegm": "guaifenesin", "sore throat": "benzydamine",
                "mera gala kharab hai": "benzydamine", "my nose is blocked": "xylometazoline", "runny nose and sneezing": "cetirizine",
                "my knee hurts": "diclofenac", "I sprained my ankle": "diclofenac", "loose motions": "oral rehydration salts",
                "acidity after eating": "alginate", "my eyes are red and itchy": "olopatadine", "I have piles": "ispaghula",
                "I have scabies": "permethrin", "burning when I urinate": "nitrofurantoin", "stomach is bloated with gas": "simethicone",
                "travel sickness": "dimenhydrinate", "threadworms": "mebendazole", "mujhe kharish hai": "cetirizine"}.items():
            found = names(told)
            self.assertEqual(found[:1], [first], told)
        for told in ("ring rash", "itchy hives", "dry cough", "runny nose", "loose motions", "acidity", "red itchy eyes", "scabies"):
            self.assertFalse(PAINKILLERS & set(names(told)), told)

    def test_a_painkiller_stays_where_it_is_the_treatment(self):
        for told in ("I have a fever", "my tooth hurts", "mere daant me dard hai", "period cramps", "headache"):
            self.assertTrue(PAINKILLERS & set(names(told)), told)

    def test_no_anti_inflammatory_with_a_fever(self):
        for told in ("fever and headache", "bukhar and my knee hurts", "toothache with fever", "chicken pox"):
            self.assertFalse({"ibuprofen", "diclofenac"} & set(names(told)), told)
            self.assertIn("paracetamol", names(told), told)
        self.assertIn("ibuprofen", names("no fever, but a bad toothache"))

    def test_only_one_anti_inflammatory_at_a_time(self):
        found = names("my back hurts and my knee hurts")
        self.assertEqual(len({"ibuprofen", "diclofenac"} & set(found)), 1)

    def test_denied_symptoms_bring_no_medicine(self):
        self.assertNotIn("dextromethorphan", names("sore throat but no cough"))

    def test_words_that_only_look_like_an_illness(self):
        for told in ("my hair is falling for a period of two weeks", "my teeth are yellow", "i take a muscle relaxant", "worms in my dog",
                     "i burned my hand on the gas stove", "my hands are cold", "pain in my chest", "i went to a spinning class",
                     "my elbow skin feels strange and bumpy", "i went back home"):
            self.assertEqual([e["id"] for e in condition_medicines.find(told)], [], told)
        for told, illness in (("mujhe zor zor se khansi hai", "dry_cough"), ("my back teeth hurt", "toothache"), ("gale me dard hai", "sore_throat"),
                              ("ghutne me dard hai", "joint_or_muscle"), ("i have a cold", "runny_nose"), ("kaan me dard", "ear_pain"),
                              ("my eyes are fine but my skin itches", "itch"), ("my hand hurts", "joint_or_muscle")):
            self.assertEqual([e["id"] for e in condition_medicines.find(told)], [illness], told)

    def test_allergy_and_age(self):
        profile = patient_profile.new_profile()
        patient_profile.parse("i am allergic to ibuprofen", profile, raw="I am allergic to ibuprofen")
        found = {m["ingredient"] or m["name"]: m["status"] for m in shown("my back hurts", profile)}
        self.assertEqual(found["ibuprofen"], "avoid")
        self.assertIn("paracetamol", found)                      # the replacement
        self.assertNotIn("paracetamol", names("my back hurts"))
        self.assertNotIn("dextromethorphan", names("dry cough", {**patient_profile.new_profile(), "age": 8}))

    def test_the_protocol_medicine_makes_room(self):
        start = [{"ingredient": "oral rehydration salts", "name": "ORS", "status": "option"},
                 {"ingredient": "cetirizine", "name": "Cetirizine", "status": "avoid"}]
        found = [m["ingredient"] for m in shown("period cramps", start=start)]
        self.assertEqual(found, ["ibuprofen", "paracetamol", "cetirizine"])

    def test_every_entry_is_complete_and_passes_the_relevance_check(self):
        ids = {e["id"] for e in condition_medicines.conditions()}
        for entry in condition_medicines.conditions():
            self.assertTrue(entry["source"].startswith("https://www.nhs.uk/conditions/"), entry["id"])
            self.assertTrue(entry["doctor"] and set(entry["unless"]) <= ids, entry["id"])
            for medicine in entry["medicines"]:
                option = {"condition": entry["label"], "ingredient": medicine["ingredient"], "brands": [], "purpose": medicine["purpose"]}
                self.assertTrue(medicine_fit.fits(option, entry["label"]), (entry["id"], medicine["ingredient"]))
                self.assertNotRegex(medicine["purpose"], r"\d+\s*(?:mg|ml|times|tablets?)\b")

    def test_the_gel_has_the_gel_photo(self):
        gel = next(m for m in shown("my knee hurts") if m["ingredient"] == "diclofenac")
        self.assertIn("Emulgel", gel["example"]["product_name"])


class PainkillerRelevanceTests(unittest.TestCase):
    def test_no_painkiller_without_pain_or_fever(self):
        for told in ("itchy ring rash", "my hair is falling out", "I have dandruff"):
            self.assertFalse(medicine_fit.fits({"ingredient": "Paracetamol", "condition": "Skin problem"}, told), told)
        self.assertTrue(medicine_fit.fits({"ingredient": "Paracetamol", "condition": "Shingles"}, "burning rash"))


class SameAdviceInTextAndCardsTests(unittest.TestCase):
    def test_a_medicine_for_another_illness_is_cut_from_the_text(self):
        usual = main._usual_medicines("round itchy ring on my arm", patient_profile.new_profile())
        reply = "It sounds like a ring rash. An antihistamine such as cetirizine can reduce itching. Keep the skin dry."
        self.assertEqual(main._without_other_medicines(reply, usual), "It sounds like a ring rash. Keep the skin dry.")
        kept = "You have already taken cetirizine. Clotrimazole cream is often used."
        self.assertEqual(main._without_other_medicines(kept, usual), kept)
        self.assertEqual(main._without_other_medicines(reply, []), reply)


class MisreadDenialTests(unittest.TestCase):
    def test_a_message_without_a_denial_denies_nothing(self):
        reading = {"status": "validated", "negated_symptoms": ["limb or joint pain"]}
        for message, kept in (("my knee joint is hurting since a month", False), ("i have no joint pain", True), ("jor me dard nahi hai", True)):
            record = symptom_tracker.new_record()
            ai_reasoning.merge_understanding(reading, record, consultation.ensure(None), message=message)
            self.assertEqual("limb or joint pain" in record["symptoms"], kept, message)


class WaitingForMedicineTests(unittest.TestCase):
    """Somebody who asked for a medicine gets it, whatever the AI model calls the message and when it stops answering."""

    def chat(self, messages, kind="symptom", limit_after=99):
        self.asked = 0

        def answer(prompt, payload, max_tokens=0, **_):
            if prompt != ai_reasoning.OPEN_REPLY_PROMPT:
                return None
            self.asked += 1
            return None if self.asked > limit_after else {
                "kind": kind, "urgency": "routine", "reply": "I understand you are dealing with piles. Do you have any bleeding?"}
        client = main.app.test_client()
        with patch("app.ai.ai_reasoning._reasoning_available", return_value=True), \
                patch("app.ai.ai_reasoning.generate_structured_response", side_effect=answer):
            return [client.post("/chat", json={"message": m}).get_json()["messages"][-1]["text"] for m in messages]

    def test_the_medicine_comes_with_the_first_answer(self):
        for kind in ("symptom", "health_question"):
            self.assertIn("Ispaghol", self.chat(["i have piles, give me medicine"], kind)[0], kind)

    def test_the_medicine_still_comes_when_the_ai_stops_answering(self):
        replies = self.chat(["i have piles since a week", "no bleeding"], limit_after=1)
        self.assertNotIn("Ispaghol", replies[0])
        self.assertIn("Ispaghol", replies[1])
        self.assertNotIn("Please send that again", replies[1])


class ChatTests(unittest.TestCase):
    def setUp(self):
        off = patch.dict("os.environ", {"GROQ_LLM_ENABLED": "0"})
        off.start()
        self.addCleanup(off.stop)
        self.client = main.app.test_client()

    def say(self, text):
        return self.client.post("/chat", json={"message": text}).get_json()["messages"][-1]["text"]

    def test_the_fallback_still_answers_when_groq_is_at_its_limit(self):
        for told, medicine in (("my tooth hurts since last night", "Brufen"), ("i have piles", "Ispaghol"), ("i sprained my ankle", "Emulgel")):
            self.client = main.app.test_client()
            reply = self.say(told)
            self.assertIn(medicine, reply, told)
            self.assertIn("see a doctor if", reply)

    def test_the_first_complaint_is_remembered_to_the_end(self):
        reply = self.say("i have a round itchy ring rash on my arm since a week")
        for answer in ("no", "no", "no medicine and no allergies", "no", "no", "no", "no", "no"):
            if "consult-card" in reply:
                break
            reply = self.say(answer)
        self.assertIn("Canesten", reply)
        self.assertNotIn("Calpol", reply)
        self.assertIn("Based on the NHS", reply)


if __name__ == "__main__":
    unittest.main()
