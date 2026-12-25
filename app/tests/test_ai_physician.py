"""The AI-led consultation, the trained models and what was learned from scenarios.txt."""

import hashlib
import json
import os
import unittest
from unittest.mock import patch

from app.ai import ai_reasoning, groq_responder, scenario_style, symptom_model
from app.clinical import consultation
from app.conversation import patient_profile
from app.conversation.intent_classifier import urdu_duration, urdu_short_answer
from app.tests.test_adaptive_consultation import _Case

SAFETY = {"id": "warning:difficulty_breathing+chest_pain", "kind": "warning", "symptoms": [], "required": True,
          "text": "Do you have either trouble breathing or chest pain?", "reason": {"tier": "safety"}}
MEDICINE = {"id": "profile:allergies", "kind": "profile", "field": "allergies", "symptoms": [], "required": True,
            "text": "Do you have any allergies?", "reason": {"tier": "medicine_safety"}}
SIGNS = ("trouble breathing", "chest pain")


class ReasoningSettingTests(unittest.TestCase):
    def test_hidden_reasoning_is_limited_only_on_models_that_accept_the_setting(self):
        with patch.dict(os.environ, {"GROQ_REASONING_EFFORT": ""}):
            self.assertEqual(groq_responder._reasoning_setting("openai/gpt-oss-120b"), {"reasoning_effort": "low"})
        self.assertEqual(groq_responder._reasoning_setting("qwen/qwen3.8-27b"), {"reasoning_effort": "none"})
        self.assertEqual(groq_responder._reasoning_setting("llama-3.3-70b-versatile"), {})


class FeverWhereDengueIsCommonTests(_Case):
    """From a live conversation that was once told self-care was enough and offered an insecticide."""

    def ask(self, *messages):
        def answer(prompt, payload, max_tokens=0):
            if prompt == ai_reasoning.PHYSICIAN_PROMPT:
                return {"reply": "I see. It would help to know more.", "question": None, "covers_check": False}
            return None
        with patch("app.ai.ai_reasoning._reasoning_available", return_value=True), \
                patch("app.ai.ai_reasoning.generate_structured_response", side_effect=answer):
            return [self.say(m) for m in messages]

    def test_joint_pain_and_mosquitoes_lead_to_a_blood_test_not_self_care(self):
        replies = self.ask("I have had high fever with chills and my joints hurt since yesterday",
                           "No, none of those", "there are a lot of mosquitoes in my street",
                           "no medicine and no allergies")
        self.assertIn("allergies", replies[1])
        self.assertNotIn("care plan", replies[1] + replies[2])
        self.assertIn("please arrange to see a doctor", replies[3])
        self.assertIn("dengue and malaria can only be ruled out with a blood test", replies[3])
        self.assertNotIn("help to know more", replies[3])

    def test_no_mosquitoes_is_not_recorded_as_exposure(self):
        self.ask("I have fever and chills since yesterday", "no", "there are no mosquitoes here")
        self.assertNotIn("exposure", self.cons()["findings"])

    def test_nothing_in_the_rules_never_means_self_care_is_enough(self):
        self.assertEqual(consultation.next_action_level({"patterns": []}, {}), "see_doctor_soon")

    def test_products_that_are_not_a_treatment_are_dropped(self):
        def names(condition):
            plan = {"medicines": []}
            consultation.add_ai_medicines(plan, {"status": "validated", "options": [
                {"condition": condition, "ingredient": name, "brands": [], "form": None, "purpose": "",
                 "prescription_only": False}
                for name in ("Permethrin", "Oscillococcinum", "DEET repellent", "Paracetamol")]},
                patient_profile.new_profile(), [])
            return [m["name"].split(" ")[0] for m in plan["medicines"]]
        self.assertEqual(names("Viral infection"), ["Paracetamol"])
        self.assertEqual(names("Scabies"), ["Permethrin", "Paracetamol"])


class MedicineRequestTests(_Case):
    def test_asking_for_medicine_shows_checked_medicines_even_when_the_ai_asks_something(self):
        def answer(prompt, payload, max_tokens=0):
            if prompt == ai_reasoning.OPEN_REPLY_PROMPT:
                return {"kind": "symptom", "urgency": "routine", "reply": "This is often acne. It is applied once daily "
                        "in the evening. Have you used any acne products so far?"}
            if prompt == ai_reasoning.MEDICINES_PROMPT:
                return {"options": [{"condition": "Acne", "ingredient": "Adapalene", "brands": [], "form": "gel",
                                     "purpose": "Helps clear blocked pores.", "prescription_only": False}]}
            return None
        with patch("app.ai.ai_reasoning._reasoning_available", return_value=True), \
                patch("app.clinical.condition_medicines.find", return_value=[]), \
                patch("app.ai.ai_reasoning.generate_structured_response", side_effect=answer):
            self.say("I have pimples on my face")
            reply = self.say("its been a week what medicines did use to stop it")
        self.assertIn("Adapalene", reply)
        self.assertIn("Not for use in pregnancy", reply)
        self.assertNotIn("once daily", reply)
        self.assertIn("Adapco Gel", self.say("can please provide the image of the tube"))
        self.assertIn('<img src="/product-image/', self.client.get("/").get_data(as_text=True))

    def test_mentioning_a_medicine_is_not_asking_for_one(self):
        from app.main import _asks_for_medicine
        for text in ("I took no medicine", "no it doesn't hurt", "I am allergic to that medicine"):
            self.assertFalse(_asks_for_medicine(text), text)
        for text in ("kaunsi dawai loon", "what treatment do you suggest", "what can I use for this"):
            self.assertTrue(_asks_for_medicine(text), text)

    def test_schedules_are_removed(self):
        for text in ("Apply it once daily in the evening.", "Use it two times a day.", "Repeat every 4 to 6 hours.",
                     "Wash it twice daily.", "Use each product every other day."):
            self.assertEqual(ai_reasoning.safe_sentences(text)[0], "", text)


class UrduAnswerTests(_Case):
    def test_short_answers(self):
        for text, meaning in (("nahi, aisa kuch nahi", "no, none of those"), ("jee nahi", "no, none of those"),
                              ("\u062c\u06cc \u0646\u06c1\u06cc\u06ba", "no, none of those"), ("haan ji", "yes"),
                              ("pata nahi", "not sure"), ("nahi, magar bukhar hai", "nahi, magar bukhar hai"),
                              ("no", "no")):
            self.assertEqual(urdu_short_answer(text), meaning)

    def test_roman_urdu_duration_is_recorded(self):
        self.assertEqual(urdu_duration("mujhe do din se bukhar hai"), "mujhe since two days bukhar hai")
        self.assertEqual(urdu_duration("ek hafte se, kal raat se"), "since one week, since last night")
        self.assertEqual(urdu_duration("what do I do now"), "what do I do now")
        self.say("I have a headache do din se")
        self.assertIn("two days", str(self.symptoms()["headache"]["onset"]))

    def test_start_time_is_kept_when_only_the_ai_recognised_the_symptom(self):
        def answer(prompt, payload, max_tokens=0):
            if "language-understanding step" in prompt:
                return {"understood_symptoms": ["headache"], "negated_symptoms": [], "duration": "do din"}
            return None
        with patch("app.ai.ai_reasoning._reasoning_available", return_value=True), \
                patch("app.ai.ai_reasoning.generate_structured_response", side_effect=answer):
            self.say("mujhe do din se sar mein dard hai")
        self.assertEqual(self.symptoms()["headache"]["onset"], "two days")

    def test_no_in_roman_urdu_answers_the_warning_question(self):
        first = self.say("I have a headache since two days")
        self.assertIn("stiff neck", first)
        self.assertIn("you have none of these: a stiff neck", self.say("nahi, aisa kuch nahi"))
        self.assertNotIn("p", self.warnings().values())


class PhysicianTurnTests(unittest.TestCase):
    def turn(self, response, **kw):
        with patch("app.ai.ai_reasoning._reasoning_available", return_value=True), \
                patch("app.ai.ai_reasoning.generate_structured_response", return_value=response):
            return ai_reasoning.physician_turn("I have a cough", [], ["cough"], **kw)

    def test_an_english_patient_is_not_answered_in_roman_urdu(self):
        result = self.turn({"reply": "That sounds tiring.", "covers_check": False,
                            "question": "Kya aap ko aankh mein dard hai?"}, check=MEDICINE)
        self.assertEqual(result["selected_question"]["text"], MEDICINE["text"])

    def test_reply_language_follows_the_newest_clear_message(self):
        for said, language in ((["I have a sore throat today"], "English"), (["mujhe bukhar hai"], "Roman Urdu"),
                               (["yes", "mujhe do din se bukhar hai"], "Roman Urdu"),
                               (["\u0645\u062c\u06be\u06d2 \u0628\u062e\u0627\u0631 \u06c1\u06d2"], "Urdu"), (["no"], "English")):
            self.assertEqual(ai_reasoning.reply_language(said), language)

    def test_one_badly_typed_optional_field_does_not_lose_the_answer(self):
        result = self.turn({"reply": ["I see.", "That sounds tiring."], "question": {"text": "x"},
                            "covers_check": False}, check=MEDICINE)
        self.assertEqual((result["status"], result["reply"]), ("validated", "I see. That sounds tiring."))

    def test_safety_check_may_be_reworded_when_every_sign_is_kept(self):
        text = "Any tightness or pain in your chest, or trouble breathing?"
        result = self.turn({"reply": "That sounds tiring.", "question": text, "covers_check": True},
                           check=SAFETY, check_signs=SIGNS)
        self.assertEqual((result["selected_question"]["id"], result["selected_question"]["text"]),
                         (SAFETY["id"], text))

    def test_dropping_a_sign_restores_the_original_question(self):
        result = self.turn({"reply": "That sounds tiring.", "question": "Any chest pain?", "covers_check": True},
                           check=SAFETY, check_signs=SIGNS)
        self.assertEqual(result["selected_question"]["text"], SAFETY["text"])

    def test_safety_check_cannot_be_postponed_or_skipped(self):
        for question in ("Do you smoke?", None):
            result = self.turn({"reply": "I see.", "question": question, "covers_check": False},
                               check=SAFETY, check_signs=SIGNS)
            self.assertEqual(result["selected_question"]["id"], SAFETY["id"])

    def test_own_question_may_come_before_a_medicine_check_until_the_budget_is_used(self):
        response = {"reply": "I see.", "question": "Is the cough dry?", "covers_check": False}
        self.assertEqual(self.turn(response, check=MEDICINE)["selected_question"]["kind"], "ai_followup")
        self.assertEqual(self.turn(response, check=MEDICINE, own_questions_left=0)["selected_question"], MEDICINE)

    def test_reply_may_name_possibilities_but_not_doses_or_certainty(self):
        result = self.turn({"reply": "This might be a viral infection. You definitely have pneumonia. "
                                     "Take 500 mg paracetamol.", "question": None})
        self.assertEqual(result["reply"], "This might be a viral infection.")
        self.assertIsNone(result["selected_question"])


class PhysicianConversationTests(_Case):
    def talk(self, message, physician):
        seen = {}

        def fake(prompt, payload, max_tokens=700):
            if prompt is ai_reasoning.PHYSICIAN_PROMPT:
                seen.update(payload)
                return physician
            if "language-understanding" in prompt:
                return {"understood_symptoms": [], "negated_symptoms": []}
            return None
        with patch.multiple("app.ai.ai_reasoning", _reasoning_available=lambda: True,
                            generate_structured_response=fake):
            return self.say(message), seen

    def test_ai_reply_replaces_the_template_and_sees_learned_examples(self):
        reply, seen = self.talk("I have fever and severe body aches for three days",
                                {"reply": "Three days of fever with body aches must be exhausting.",
                                 "question": None, "covers_check": False})
        self.assertTrue(reply.startswith("Three days of fever with body aches must be exhausting."))
        self.assertIn("mosquito", json.dumps(seen["similar_consultations"]))
        self.assertTrue(seen["safety_check"])
        self.assertIn("?", reply)                       # the outstanding safety check is still asked

    def test_emergency_never_reaches_the_ai(self):
        reply, seen = self.talk("I have crushing chest pain and can't breathe", {"reply": "Relax."})
        self.assertEqual(seen, {})
        self.assertIn("emergency", reply.lower())


class LearnedQuestionTests(_Case):
    def setUp(self):
        super().setUp()
        self._learned = patch.dict(os.environ, {"ANNA_LEARNED_QUESTIONS": "1"})
        self._learned.start()

    def tearDown(self):
        self._learned.stop()
        super().tearDown()

    def test_scenario_question_is_asked_answered_and_followed_by_the_card(self):
        replies = [self.say("I have burning when I pee since yesterday")]
        for _ in range(12):
            if "consult-card" in self.raw[-1]:
                break
            replies.append(self.say("No"))
        self.assertIn("consult-card", self.raw[-1])
        self.assertIn("Have you had similar infections before?", " ".join(replies))
        self.assertLessEqual(len(self.cons()["learned"]), scenario_style.LEARNED_LIMIT)
        self.assertIn("no", [item["answer"] for item in self.cons()["learned"].values()])
        asked = self.questions(replies)
        self.assertEqual(len(asked), len(set(asked)))
        self.assertLess(max(self.cookies), 4096)

    def test_questions_about_danger_signs_are_left_to_the_warning_rules(self):
        record = {"symptoms": {"diarrhea": {"status": "present"}}, "asked": []}
        first = scenario_style.next_question(record, {})
        self.assertNotIn("blood", first["text"])

    def test_nobody_is_asked_how_high_a_fever_they_never_reported_is(self):
        self.say("I have a sore throat since yesterday and I am allergic to ibuprofen")
        for answer in ("no", "no", "no medicine", "no", "no", "no", "no"):
            if "consult-card" in self.raw[-1]:
                break
            self.say(answer)
        replies = " ".join(self.raw)
        self.assertIn("consult-card", self.raw[-1])
        self.assertNotIn("How high has the fever been", replies)
        self.assertEqual(replies.count("Do you have a fever"), 1)
        self.assertNotIn("lost weight", replies)

    def test_a_fever_question_is_only_asked_when_it_is_not_known(self):
        asked = ["learned:s" + hashlib.sha256(
            b"Any contact with someone who had similar symptoms recently?").hexdigest()[:8]]
        record = {"symptoms": {"cough": {"status": "present", "onset": "yesterday"}}, "asked": asked}
        question = scenario_style.next_question(record, {})
        self.assertEqual((question["kind"], question["features"]), ("features", ["fever"]))
        for status in ("present", "denied"):
            record["symptoms"]["fever"] = {"status": status}
            self.assertNotIn("fever", (scenario_style.next_question(record, {}) or {"text": ""})["text"].lower(), status)

    def test_the_ai_gets_no_example_that_assumes_a_fever(self):
        def doctor(symptoms, text=""):
            return " ".join(x["doctor"] for e in scenario_style.examples_for(symptoms, text) for x in e["exchanges"])
        self.assertNotIn("fever been", doctor(["throat discomfort"]))
        self.assertIn("fever been", doctor(["throat discomfort", "fever"]))


class TrainedModelTests(unittest.TestCase):
    def test_classifier_reads_patient_wording(self):
        matches = symptom_model.classify_complaint(
            "I have a burning sensation when I urinate and I need to go to the toilet all the time, my urine is cloudy")
        self.assertEqual(matches[0]["condition"], "urinary tract infection")

    def test_classifier_stays_silent_when_unsure(self):
        for text in ("hello there", "my tooth broke", "what is the weather like in lahore today"):
            self.assertEqual(symptom_model.classify_complaint(text), [])

    def test_answers_change_the_ranking_and_the_next_question(self):
        cold = {"E_201": True, "E_181": True, "E_97": True}
        question = symptom_model.next_question(cold)
        self.assertNotIn(question["feature"], cold)
        before = symptom_model.rank_conditions(cold)
        after = symptom_model.rank_conditions({**cold, "E_226": True, "E_169": True, "E_170": True, "E_91": False})
        self.assertNotEqual(before[0]["condition"], after[0]["condition"])

    def test_serious_matches_are_not_named_to_the_patient(self):
        found = symptom_model.possibilities("", {"pain:chest": True, "E_66": True, "E_50": True})
        self.assertTrue(found["needs_examination"])
        self.assertNotIn("NSTEMI", " ".join(found["names"]))

    def test_recorded_evaluation_meets_a_floor(self):
        with open(os.path.join(symptom_model.MODELS_DIR, "evaluation.json"), encoding="utf-8") as handle:
            scores = json.load(handle)
        self.assertGreaterEqual(scores["complaint_classifier"]["top1"], 0.9)
        self.assertGreaterEqual(scores["symptom_model"]["short_consultation_5_questions"]["top3"], 0.85)


if __name__ == "__main__":
    unittest.main()
