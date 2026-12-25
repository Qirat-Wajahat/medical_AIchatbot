"""Intent recognition and conversation-understanding tests."""

import html
import os
import re
import unittest
from unittest.mock import patch

from app.main import app
from app.ai import groq_responder
from app.conversation.intent_classifier import (
    EMERGENCY, FOLLOW_UP, GENERAL_INFO, GREETING, INTRODUCTION, MEDICINE_INFO, PAST_SYMPTOM,
    SMALL_TALK, SYMPTOM_REPORT, THIRD_PARTY, UNCLEAR, classify, normalize,
)


def _plain(reply_html):
    text = re.sub(r"<[^>]+>", " ", reply_html)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


class IntentClassificationTests(unittest.TestCase):
    TABLE = [
        ("Hello", GREETING),
        ("hy", GREETING),
        ("good morning!", GREETING),
        ("I'm Qirat", INTRODUCTION),
        ("im qirat", INTRODUCTION),
        ("My name is Qirat", INTRODUCTION),
        ("You can call me Qirat", INTRODUCTION),
        ("I'm new here", INTRODUCTION),
        ("Nice to meet you", INTRODUCTION),
        ("What is a fever?", GENERAL_INFO),
        ("what is a fever", GENERAL_INFO),
        ("What causes fever?", GENERAL_INFO),
        ("What causes headaches?", GENERAL_INFO),
        ("Explain diabetes", GENERAL_INFO),
        ("What is blood pressure?", GENERAL_INFO),
        ("Why do people develop allergies?", GENERAL_INFO),
        ("Can fever cause headaches?", GENERAL_INFO),
        ("Does stress cause headaches?", GENERAL_INFO),
        ("what should i do if i have a fever", GENERAL_INFO),
        ("I have a fever", SYMPTOM_REPORT),
        ("My head hurts", SYMPTOM_REPORT),
        ("I've been coughing since yesterday", SYMPTOM_REPORT),
        ("I feel dizzy", SYMPTOM_REPORT),
        ("Hi, I have a sore throat", SYMPTOM_REPORT),
        ("My mother has a fever", THIRD_PARTY),
        ("My brother has a headache", THIRD_PARTY),
        ("My friend has been coughing", THIRD_PARTY),
        ("I had a fever yesterday", PAST_SYMPTOM),
        ("I had a fever last week", PAST_SYMPTOM),
        ("I used to experience headaches", PAST_SYMPTOM),
        ("My cough disappeared yesterday", PAST_SYMPTOM),
        ("Tell me about paracetamol", MEDICINE_INFO),
        ("What are the side effects of ibuprofen?", MEDICINE_INFO),
        ("Severe difficulty breathing", EMERGENCY),
        ("I have severe chest pain", EMERGENCY),
        ("my mother cant breathe", EMERGENCY),
        ("I think I might have chest pain", EMERGENCY),
        ("thanks", SMALL_TALK),
        ("who are you?", SMALL_TALK),
        ("fever", UNCLEAR),
        ("asdf qwer", UNCLEAR),
    ]

    def test_classification_table(self):
        for message, expected in self.TABLE:
            with self.subTest(message=message):
                self.assertEqual(classify(message).intent, expected, classify(message).reasons)

    def test_contextual_follow_up_resolves_pronoun_to_last_topic(self):
        result = classify("What causes it?", {"last_topic": "fever"})
        self.assertEqual((result.intent, result.topic, result.aspect), (FOLLOW_UP, "fever", "causes"))
        result = classify("What usually helps?", {"last_topic": "headache"})
        self.assertEqual((result.intent, result.topic, result.aspect), (FOLLOW_UP, "headache", "care"))

    def test_informal_spelling_and_typos(self):
        self.assertEqual(normalize("wat is fevr"), "what is fever")
        self.assertEqual(classify("wat is fevr").intent, GENERAL_INFO)
        self.assertEqual(classify("whats a feaver").intent, GENERAL_INFO)
        self.assertEqual(classify("i hav a fevr").intent, SYMPTOM_REPORT)
        self.assertEqual(classify("hw to prevent flu").aspect, "prevention")
        self.assertEqual(classify("my hed hurts").intent, SYMPTOM_REPORT)

    def test_names_are_extracted_without_inventing_them(self):
        self.assertEqual(classify("im qirat").name, "Qirat")
        self.assertEqual(classify("my name is syeda qirat").name, "Syeda Qirat")
        for message in ("I'm tired", "I'm not feeling well", "I'm new here", "I'm sick", "I am fine"):
            with self.subTest(message=message):
                self.assertIsNone(classify(message).name)

    def test_short_replies_continue_an_active_symptom_conversation(self):
        ctx = {"symptom_active": True}
        for message in ("It started yesterday", "Since this morning", "it is getting worse"):
            with self.subTest(message=message):
                self.assertEqual(classify(message, ctx).intent, SYMPTOM_REPORT)

    def test_pending_clarification_answers(self):
        pending = {"type": "past", "symptoms": ["fever"], "topic": "fever"}
        self.assertEqual(classify("yes, still", {"pending": pending}).intent, SYMPTOM_REPORT)
        self.assertEqual(classify("no it's gone", {"pending": pending}).intent, FOLLOW_UP)

    def test_emergency_is_never_suppressed_by_other_intents(self):
        for message in (
            "Hello, my name is Qirat and I have severe difficulty breathing",
            "thanks, but now I have chest pain",
            "I had chest pain an hour ago",
            "What should I do? I can't breathe",
            "Tell me about paracetamol, I also have crushing chest pain",
        ):
            with self.subTest(message=message):
                self.assertEqual(classify(message).intent, EMERGENCY)

    def test_educational_question_about_emergency_topic_carries_guidance(self):
        result = classify("What is chest pain?")
        self.assertEqual(result.intent, GENERAL_INFO)
        self.assertTrue(result.emergency_note)


class ConversationTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"})
        self._env.start()
        groq_responder.guard.reset()

    def tearDown(self):
        self._env.stop()

    def _chat(self, client, message):
        response = client.post("/chat", json={"message": message})
        self.assertEqual(response.status_code, 200)
        return _plain(response.get_json()["messages"][-1]["text"])

    def test_reported_bug_conversation(self):
        with app.test_client() as client:
            self.assertIn("Hello", self._chat(client, "hy"))
            self.assertEqual(self._chat(client, "im qirat"),
                             "Nice to meet you, Qirat! How can I help you today?")
            answer = self._chat(client, "what is a fever")
            self.assertIn("temporary rise in body temperature", answer)
            self.assertNotIn("experiencing", answer.lower())
            follow = self._chat(client, "What causes it?")
            self.assertIn("several causes", follow)
            self.assertIn("infection", follow.lower())
            with client.session_transaction() as sess:
                self.assertEqual(sess["user_name"], "Qirat")
                self.assertNotIn("fever", (sess.get("symptom_context") or {}).get("confirmed_symptoms", []))
                self.assertEqual(sess.get("symptom_history") or [], [])

    def test_general_question_after_symptoms_does_not_add_symptoms(self):
        with app.test_client() as client:
            self._chat(client, "I have a cough")
            self._chat(client, "What is diabetes?")
            with client.session_transaction() as sess:
                confirmed = sess["symptom_context"]["confirmed_symptoms"]
                history = sess["symptom_history"]
        self.assertEqual(confirmed, ["cough"])
        self.assertEqual(history, ["I have a cough"])

    def test_context_switch_between_unrelated_topics(self):
        with app.test_client() as client:
            self._chat(client, "What is a fever?")
            self._chat(client, "Explain diabetes")
            follow = self._chat(client, "how do I prevent it?")
        self.assertIn("diabetes", follow.lower())
        self.assertNotIn("fever", follow.lower())

    def test_third_party_symptoms_are_not_attributed_to_the_user(self):
        with app.test_client() as client:
            reply = self._chat(client, "My mother has a fever")
            with client.session_transaction() as sess:
                context = sess.get("symptom_context") or {}
        self.assertIn("your mother", reply)
        self.assertNotIn("you're experiencing", reply.lower())
        self.assertNotIn("fever", context.get("confirmed_symptoms", []))

    def test_past_symptom_asks_whether_it_is_current(self):
        with app.test_client() as client:
            reply = self._chat(client, "I had a fever last week")
            self.assertIn("still experiencing it now", reply)
            self.assertIn("glad", self._chat(client, "no it's gone").lower())
            with client.session_transaction() as sess:
                self.assertNotIn("fever", (sess.get("symptom_context") or {}).get("confirmed_symptoms", []))
        with app.test_client() as client:
            self._chat(client, "I had a fever yesterday")
            reply = self._chat(client, "yes, still")
            self.assertIn("fever", reply.lower())
            with client.session_transaction() as sess:
                self.assertIn("fever", sess["symptom_context"]["confirmed_symptoms"])

    def test_ambiguous_message_asks_one_clarifying_question(self):
        with app.test_client() as client:
            reply = self._chat(client, "fever")
            self.assertEqual(reply.count("?"), 1)
            self.assertIn("yourself", reply)
            # Once it is the patient's own fever, the consultation starts with the fever's
            # emergency screen (one question), not a fixed questionnaire.
            reply = self._chat(client, "myself")
            self.assertIn("You mentioned fever", reply)
            self.assertEqual(reply.count("?"), 1)

    def test_medicine_information_has_no_doses(self):
        with app.test_client() as client:
            reply = self._chat(client, "Tell me about paracetamol")
        self.assertIn("pain", reply.lower())
        self.assertIn("can't give personal doses", reply)
        self.assertNotRegex(reply, r"\b\d+\s*(?:mg|ml|tablets?)\b")

    def test_greeting_uses_known_name(self):
        with app.test_client() as client:
            self._chat(client, "My name is Qirat")
            self.assertIn("Qirat", self._chat(client, "hello"))

    def test_emergency_with_conversational_context_never_calls_groq(self):
        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.ai.groq_responder.urlopen") as urlopen:
                with app.test_client() as client:
                    self._chat(client, "im qirat")
                    self._chat(client, "What is a fever?")
                    reply = self._chat(client, "thanks. Actually now I have severe difficulty breathing")
                    third = self._chat(client, "my brother cant breathe")
        urlopen.assert_not_called()
        self.assertIn("emergency", reply.lower())
        self.assertIn("emergency", third.lower())

    def test_unknown_health_question_uses_safe_groq_answer_or_local_fallback(self):
        with app.test_client() as client:
            local = self._chat(client, "What is the function of the liver?")
        self.assertIn("don't have reliable general information", local)

        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real"}):
            with patch("app.main.generate_educational_answer",
                       return_value="The liver filters blood and helps digestion.") as edu:
                with app.test_client() as client:
                    good = self._chat(client, "What is the function of the liver?")
            edu.assert_called_once()
            self.assertIn("filters blood", good)
            with patch("app.main.generate_educational_answer",
                       return_value="You probably have liver disease; take 500 mg daily."):
                with app.test_client() as client:
                    unsafe = self._chat(client, "What is the function of the liver?")
        self.assertNotIn("500 mg", unsafe)
        self.assertIn("don't have reliable general information", unsafe)

    def test_groq_history_includes_assistant_turns(self):
        message = groq_responder._conversation_message({"role": "bot", "text": "<div>Hello</div>"})
        self.assertEqual(message, {"role": "assistant", "content": "Hello"})


if __name__ == "__main__":
    unittest.main()
