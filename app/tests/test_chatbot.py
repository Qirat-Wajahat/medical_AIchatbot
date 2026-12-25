import json
import re
import html
import os
import tempfile
import unittest
from io import BytesIO
from unittest.mock import patch

from app.main import app
from app.conversation.symptom_analyzer import analyze_conversation, analyze_symptoms
from app.clinical.medicine_retriever import MedicineRetriever
from app.ai.groq_responder import generate_conversational_response
from app.clinical.medicine_context import (
    AGE_QUESTION,
    classify_medicine_intent,
    is_possible_overdose,
    new_patient_context,
    update_patient_context,
)


class MedicalChatbotTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        os.environ["GROQ_LLM_ENABLED"] = "0"

    @staticmethod
    def catalog_record(**overrides):
        record = {
            "name": "Example 200 mg Tablets",
            "@type": "Tablet",
            "url": "/products/example-200-tablets",
            "image": "https://example.test/example-200-tablets.jpg",
            "symptoms": "",
            "usage": "Take one tablet by mouth twice daily",
        }
        record.update(overrides)
        return record

    def test_greeting_is_local(self):
        with app.test_client() as client:
            response = client.post("/chat", json={"message": "hello"})
            self.assertEqual(response.status_code, 200)
            payload = response.get_json()
            text = payload["messages"][-1]["text"]
            self.assertIn("Hello", text)
            self.assertNotIn("fever", text.lower())

    def test_original_flu_and_tiredness_message_is_processed(self):
        from app.main import analyze_symptoms as app_analyze
        message = "I am suffering from flu since last night and feeling tired. What should I do?"
        result = app_analyze(message)
        structured = result["analysis"]
        self.assertIn("flu-like illness", structured.confirmed)
        self.assertIn("fatigue", structured.confirmed)
        self.assertEqual(structured.duration, "since last night")
        self.assertNotIn("How can I help today?", result["bot_message"])

    def test_imperfect_english_fever_and_lazy(self):
        result = analyze_symptoms("From last night I feel fever and very lazy.")
        self.assertIn("fever", result.confirmed)
        self.assertIn("fatigue", result.confirmed)
        self.assertIn("from last night", result.duration or "")

    def test_single_vague_symptom_is_insufficient(self):
        from app.main import analyze_symptoms as app_analyze
        result = app_analyze("I have a headache", user_name=None)
        self.assertFalse(result["has_catalog_matches"])
        self.assertIn("when did this start", result["bot_message"].lower())

    def test_multiple_symptoms_and_negation(self):
        result = analyze_symptoms("I have headache and fever but no cough")
        self.assertIn("fever", result.confirmed)
        self.assertIn("headache", result.confirmed)
        self.assertIn("cough", result.negated)

    def test_duration_is_preserved(self):
        result = analyze_symptoms("I have fever and cough since yesterday")
        self.assertEqual(result.duration, "since yesterday")

    def test_emergency_warning_takes_priority(self):
        from app.main import analyze_symptoms as app_analyze
        result = app_analyze("I have severe chest pain and trouble breathing")
        self.assertFalse(result["has_catalog_matches"])
        self.assertIn("emergency care now", result["bot_message"])
        self.assertNotIn("medicine-grid", result["bot_message"])

    def test_groq_cannot_override_safety_or_add_medicines(self):
        from app.main import _add_groq_response, analyze_symptoms as app_analyze
        analysis = app_analyze("I have chest pain")
        with patch("app.main.groq_is_enabled", return_value=True):
            with patch(
                "app.main.generate_conversational_response",
                return_value="Chest pain is not an emergency; take Flagyl 500mg.",
            ):
                result = _add_groq_response(analysis, [{"role": "user", "text": "I have chest pain"}])
        self.assertIn("emergency care now", result["bot_message"].lower())
        self.assertNotIn("flagyl", result["bot_message"].lower())
        self.assertNotIn("500mg", result["bot_message"].lower())

    def test_groq_food_causation_claim_falls_back_to_grounded_response(self):
        from app.main import _add_groq_response, analyze_symptoms as app_analyze
        messages = [
            "I started feeling nauseated after eating a burger last night.",
            "Now I have diarrhea.",
        ]
        analysis = app_analyze(" ".join(messages), conversation_messages=messages)
        with patch("app.main.groq_is_enabled", return_value=True):
            with patch(
                "app.main.generate_conversational_response",
                return_value="The burger probably caused food poisoning.",
            ):
                result = _add_groq_response(
                    analysis,
                    [{"role": "user", "text": messages[-1]}],
                )
        self.assertIn("does not establish the cause", result["bot_message"].lower())
        self.assertNotIn("food poisoning", result["bot_message"].lower())

    def test_symptom_negation_and_uncertainty(self):
        cases = [
            ("I have chest pain.", "chest pain", "confirmed"),
            ("I do not have chest pain.", "chest pain", "negated"),
            ("I have no fever.", "fever", "negated"),
            ("I am feeling weak.", "fatigue", "confirmed"),
            ("I am not feeling weak.", "fatigue", "negated"),
            ("I might have chest pain.", "chest pain", "suspected"),
        ]
        for text, symptom, status in cases:
            with self.subTest(text=text):
                result = analyze_symptoms(text)
                self.assertEqual(result.symptom_status.get(symptom), status)
                self.assertEqual("chest pain" in result.emergency_signals, status == "confirmed" and symptom == "chest pain")

    def test_later_negation_updates_safety_context(self):
        result = analyze_conversation([
            "I have chest pain.",
            "I already told you I don't have chest pain.",
        ])
        self.assertEqual(result.symptom_status["chest pain"], "negated")
        self.assertNotIn("chest pain", result.emergency_signals)

        from app.main import analyze_symptoms as app_analyze
        response = app_analyze(
            "I have chest pain. I already told you I don't have chest pain.",
            conversation_messages=[
                "I have chest pain.",
                "I already told you I don't have chest pain.",
            ],
        )
        self.assertNotIn("emergency care now", response["bot_message"].lower())

    def test_negation_does_not_spill_to_following_symptom(self):
        result = analyze_symptoms("I do not have chest pain, I have fever.")
        self.assertEqual(result.symptom_status["chest pain"], "negated")
        self.assertEqual(result.symptom_status["fever"], "confirmed")
        self.assertNotIn("chest pain", result.emergency_signals)

    def test_meal_context_and_symptom_sequence_are_preserved(self):
        messages = [
            "I started feeling nauseated after eating a burger last night.",
            "Now I have diarrhea.",
        ]
        structured = analyze_conversation(messages)
        self.assertEqual(structured.confirmed, ["nausea", "diarrhea"])
        self.assertEqual(structured.symptom_sequence, ["nausea", "diarrhea"])
        self.assertEqual(structured.duration, "last night")
        self.assertEqual(structured.reported_food_context, ["after eating a burger last night"])

        from app.main import analyze_symptoms as app_analyze
        response = app_analyze(
            " ".join(messages),
            conversation_messages=messages,
        )["bot_message"].lower()
        self.assertIn("after eating a burger last night", response)
        self.assertIn("followed by diarrhea", response)
        self.assertIn("does not establish the cause", response)
        self.assertNotIn("for since", response)

        client = app.test_client()
        with client:
            client.post("/chat", json={"message": messages[0]})
            client.post("/chat", json={"message": messages[1]})
            with client.session_transaction() as flask_session:
                context = flask_session["symptom_context"]
                self.assertEqual(context["symptom_sequence"], ["nausea", "diarrhea"])
                self.assertEqual(context["reported_food_context"], ["after eating a burger last night"])

    def test_followups_skip_known_symptoms(self):
        from app.main import analyze_symptoms as app_analyze
        result = app_analyze("I have fever and diarrhea, but no cough.")
        questions = " ".join(item["question"] for item in result["follow_up_questions"]).lower()
        self.assertNotIn("fever", questions)
        self.assertNotIn("cough", questions)
        self.assertIn("vomiting", questions)

    def test_followups_do_not_repeat_asked_question(self):
        client = app.test_client()
        with client:
            first = client.post("/chat", json={"message": "I have fever and diarrhea"})
            first_text = html.unescape(first.get_json()["messages"][-1]["text"])
            first_question = re.findall(r"[^.>]*\?", first_text)[-1].strip()
            second = client.post("/chat", json={"message": "I have no vomiting"})
            second_text = html.unescape(second.get_json()["messages"][-1]["text"])
            self.assertIn(first_question, second_text)  # the unanswered warning screen stays open
            self.assertIn("don't have vomiting", second_text)
            third = client.post("/chat", json={"message": "No, I don't have trouble breathing or chest pain"})
            third_text = html.unescape(third.get_json()["messages"][-1]["text"])
            self.assertNotIn(first_question, third_text)

    def test_structured_symptoms_survive_the_recent_message_window(self):
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have fever"})
            for index in range(12):
                client.post("/chat", json={"message": f"additional note {index}"})
            with client.session_transaction() as flask_session:
                self.assertEqual(flask_session["symptom_context"]["symptom_status"]["fever"], "confirmed")

    def test_medicine_catalog_retrieval_and_card_images(self):
        retriever = MedicineRetriever("data/medicines.json")
        products = retriever.retrieve(["cough", "sore throat"], limit=3)
        self.assertTrue(products)
        self.assertTrue(all(product["image"].startswith("http") for product in products))
        self.assertNotIn("dosage", json.dumps(products).lower())

    def test_catalog_match_uses_symptoms_and_excludes_antibiotics(self):
        retriever = MedicineRetriever("data/medicines.json")
        products = retriever.retrieve(["fever", "diarrhea"], limit=10)
        names = " ".join(product["name"].lower() for product in products)
        self.assertNotIn("flagyl", names)
        self.assertNotIn("augmentin", names)
        self.assertNotIn("azomax", names)
        self.assertNotIn("cefspan", names)
        self.assertTrue(all(product["image"].startswith(("http://", "https://")) for product in products))
        self.assertTrue(all(set(product["catalog_match"]) <= {"fever", "diarrhea"} for product in products))

    def test_nasal_congestion_does_not_match_chest_congestion(self):
        catalog = [
            self.catalog_record(
                name="Chest Product",
                symptoms="Cough, Chest congestion",
            )
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(catalog, handle)
            path = handle.name
        try:
            self.assertEqual(MedicineRetriever(path).retrieve(["nasal congestion"]), [])
        finally:
            os.unlink(path)

    def test_missing_image_is_not_returned(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([{"name": "No Image Product", "symptoms": "cough", "disease": "cough", "image": ""}], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            self.assertEqual(retriever.retrieve(["cough"]), [])
        finally:
            os.unlink(path)

    def test_unrelated_message_is_not_sent_as_disease_claim(self):
        from app.main import analyze_symptoms as app_analyze
        result = app_analyze("What is the weather today?")
        self.assertFalse(result["has_catalog_matches"])
        self.assertIn("what symptom is bothering you most", result["bot_message"].lower())

    def test_session_isolation(self):
        first = app.test_client()
        second = app.test_client()
        with first:
            first.post("/chat", json={"message": "I have fever"})
        with second:
            second.post("/chat", json={"message": "hello"})
            first_history = first.get("/")
            second_history = second.get("/")
        self.assertIn(b"fever", first_history.data.lower())
        self.assertNotIn(b"I have fever", second_history.data)

    def test_groq_disabled_fallback(self):
        os.environ["GROQ_LLM_ENABLED"] = "0"
        os.environ.pop("GROQ_API_KEY", None)
        from app.ai.groq_responder import generate_supportive_opening
        self.assertEqual(generate_supportive_opening("I have fever"), "")

    def test_groq_timeout_falls_back_without_crashing(self):
        os.environ["GROQ_LLM_ENABLED"] = "1"
        os.environ["GROQ_API_KEY"] = "test-key"
        from app.ai.groq_responder import generate_supportive_opening
        with patch("app.ai.groq_responder.urlopen", side_effect=TimeoutError()):
            result = generate_supportive_opening(
                "I have fever",
                structured_context={"confirmed_symptoms": ["fever"]},
            )
        self.assertEqual(result, "")

    def test_groq_receives_conversation_and_returns_full_reply(self):
        response = BytesIO(json.dumps({
            "choices": [{
                "message": {
                    "content": json.dumps({"message": "I understand the nausea came first."})
                }
            }]
        }).encode("utf-8"))
        with patch.dict(os.environ, {
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "test-key",
            "GROQ_MODEL": "openai/gpt-oss-120b",
        }):
            with patch("app.ai.groq_responder.urlopen", return_value=response) as urlopen:
                result = generate_conversational_response(
                    [
                        {"role": "user", "text": "I felt nauseated after eating."},
                        {"role": "assistant", "text": "When did that start?"},
                        {"role": "user", "text": "I have diarrhea now."},
                    ],
                    {
                        "confirmed_symptoms": ["nausea", "diarrhea"],
                        "negated_symptoms": ["chest pain"],
                        "symptom_sequence": ["nausea", "diarrhea"],
                        "follow_up_questions": [],
                    },
                )
        self.assertEqual(result, "I understand the nausea came first.")
        request_payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(request_payload["model"], "openai/gpt-oss-120b")
        self.assertEqual(
            [message["role"] for message in request_payload["messages"][-4:]],
            ["user", "assistant", "user", "user"],
        )
        self.assertIn("symptom_sequence", request_payload["messages"][-1]["content"])
        system_prompt = request_payload["messages"][0]["content"].lower()
        self.assertIn("understand the supplied conversation history", system_prompt)
        self.assertIn("denied symptoms", system_prompt)
        self.assertIn("deterministic emergency decisions", system_prompt)

    def test_chat_route_uses_groq_with_prior_turn_context(self):
        captured = []

        def responder(conversation, context):
            captured.append((conversation, context))
            return "I understand the nausea came first."

        with patch("app.main.groq_is_enabled", return_value=True):
            with patch("app.main.generate_conversational_response", side_effect=responder):
                with app.test_client() as client:
                    client.post(
                        "/chat",
                        json={"message": "I started feeling nauseated after eating a burger last night."},
                    )
                    second = client.post("/chat", json={"message": "Now I have diarrhea."})

        final_text = second.get_json()["messages"][-1]["text"]
        self.assertIn("I understand the nausea came first.", final_text)
        self.assertNotIn("<strong>Symptoms</strong>", final_text)
        self.assertNotIn("Catalog matches", final_text)
        self.assertNotIn("<strong>Next", final_text)
        self.assertNotIn("<strong>Safety", final_text)
        prior_turns, context = captured[-1]
        user_messages = [entry["text"] for entry in prior_turns if entry["role"] == "user"]
        self.assertEqual(len(user_messages), 2)
        self.assertIn("burger last night", user_messages[0])
        self.assertEqual(context["symptom_sequence"], ["nausea", "diarrhea"])
        self.assertEqual(context["reported_food_context"], ["after eating a burger last night"])

    def test_medicine_intent_and_patient_age_are_separated(self):
        self.assertEqual(classify_medicine_intent("How much medicine should I give?"), "dosage")
        self.assertEqual(
            classify_medicine_intent("Can you tell me how much quantity of the medicines should I take?"),
            "dosage",
        )
        self.assertEqual(classify_medicine_intent("How often should I use it?"), "dosage")
        self.assertEqual(classify_medicine_intent("What is the recommended dosage?"), "dosage")
        self.assertEqual(
            classify_medicine_intent("What is the recorded usage for this medicine?"),
            "dosage",
        )
        self.assertEqual(classify_medicine_intent("What are the side effects?"), "side_effects")
        self.assertEqual(classify_medicine_intent("Is this safe for a child?"), "suitability")
        self.assertEqual(classify_medicine_intent("What is this medicine for?"), "indication")
        self.assertEqual(classify_medicine_intent("What medicine should I take?"), "recommendation")
        self.assertEqual(classify_medicine_intent("What medicines should I take?"), "recommendation")
        self.assertEqual(classify_medicine_intent("What medicine do I take?"), "recommendation")
        self.assertEqual(
            classify_medicine_intent("Which medicine is relevant to my symptoms?"),
            "recommendation",
        )
        context = update_patient_context(
            "I am 34 years old, but the medicine is for my child.",
            new_patient_context(),
            awaiting_age=True,
        )
        self.assertEqual(context["user_age_months"], 408)
        self.assertIsNone(context["patient_age_months"])

        context = update_patient_context(
            "My son is 8 months old.",
            context,
            awaiting_age=True,
        )
        self.assertEqual(context["patient_age_months"], 8)
        self.assertEqual(context["intended_for"], "other:son")
        ambiguous = update_patient_context("5", new_patient_context(), awaiting_age=True)
        self.assertIsNone(ambiguous["patient_age_months"])
        self.assertTrue(ambiguous["age_conflict"])

    def _seed_displayed_products(self, client, products):
        with client.session_transaction() as flask_session:
            flask_session["displayed_products"] = [
                {
                    "name": item["name"],
                    "type": item.get("type") or item.get("@type") or "",
                    "url": item.get("url") or "",
                    "image": item.get("image") or "",
                }
                for item in products
            ]

    def test_exact_flu_and_nasal_symptom_conversation_never_retrieves_catalogue_cards(self):
        messages = [
            "Since last night I'm suffering from flu. What medicines should I take?",
            "I'm not getting much worse, but I've started sneezing, my nose is blocked, and I have a runny nose.",
            "What medicine do I take?",
        ]
        from app.main import medicine_retriever
        with patch.object(medicine_retriever, "retrieve") as retrieve:
            with app.test_client() as client:
                texts = [
                    html.unescape(client.post("/chat", json={"message": message}).get_json()["messages"][-1]["text"])
                    for message in messages
                ]
                with client.session_transaction() as flask_session:
                    symptom_context = flask_session["symptom_context"]
                    record = flask_session["symptom_record"]["symptoms"]
        retrieve.assert_not_called()
        for text in texts[:2]:
            self.assertNotIn("medicine-grid", text)
            self.assertNotIn("medicine-card", text)
        self.assertIn("safety checks", texts[0])
        self.assertIn("parent or guardian", texts[0].lower())
        # Asked again instead of answering: the medicines of the care rules, with a caution, not the same question.
        self.assertIn("Paracetamol", texts[2])
        self.assertIn("Your allergy status is not confirmed", texts[2])
        self.assertIn("Children need a pharmacist's or doctor's advice", texts[2])
        self.assertEqual(
            set(symptom_context["confirmed_symptoms"]),
            {"flu-like illness", "sneezing", "nasal congestion", "runny nose"},
        )
        self.assertEqual(set(record), {"flu-like illness", "sneezing", "nasal congestion", "runny nose"})
        self.assertTrue(record["flu-like illness"]["self_described"])

    def test_followup_medicine_question_after_symptoms_gives_safe_guidance_only(self):
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have sneezing and a runny nose."})
            response = client.post("/chat", json={"message": "What medicine do I take?"})
            text = html.unescape(response.get_json()["messages"][-1]["text"])
            with client.session_transaction() as flask_session:
                symptoms = flask_session["symptom_context"]["confirmed_symptoms"]
                displayed = flask_session.get("displayed_products")

        self.assertIn("sneezing", symptoms)
        self.assertIn("runny nose", symptoms)
        self.assertNotIn("medicine-grid", text)
        self.assertIn("safety checks", text)
        self.assertFalse(displayed)

    def test_usage_followup_for_a_referenced_product_displays_recorded_usage(self):
        catalogue = MedicineRetriever(os.path.join("data", "medicines.json"))
        product = catalogue.retrieve(["sneezing", "runny nose"], limit=1)[0]
        usage_record = catalogue.get_product_usage(product)
        with app.test_client() as client:
            client.post("/chat", json={"message": "hello"})
            self._seed_displayed_products(client, [product])
            response = client.post(
                "/chat",
                json={"message": "What is the recorded usage for this medicine?"},
            )
        text = html.unescape(response.get_json()["messages"][-1]["text"])
        self.assertEqual(usage_record["status"], "available")
        self.assertIn(usage_record["usage"], text)
        self.assertNotIn("medicine-grid", text)

    def test_medicine_request_after_symptoms_never_searches_the_catalogue(self):
        from app.main import medicine_retriever
        with patch.object(medicine_retriever, "retrieve") as retrieve:
            with app.test_client() as client:
                client.post("/chat", json={"message": "I have a headache."})
                response = client.post("/chat", json={"message": "What medicine do I take?"})
        text = html.unescape(response.get_json()["messages"][-1]["text"]).lower()
        retrieve.assert_not_called()
        self.assertIn("safety checks", text)
        self.assertNotIn("medicine-grid", text)

    def test_ambiguous_medicine_name_requests_clarification(self):
        records = [
            self.catalog_record(url="/products/one", image="https://example.test/one.jpg"),
            self.catalog_record(url="/products/two", image="https://example.test/two.jpg"),
        ]
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(records, handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            with patch("app.main.medicine_retriever", retriever):
                with app.test_client() as client:
                    client.post("/chat", json={"message": "hello"})
                    self._seed_displayed_products(client, records)
                    response = client.post(
                        "/chat",
                        json={"message": "What is the recorded usage for Example 200 mg Tablets?"},
                    )
            text = html.unescape(response.get_json()["messages"][-1]["text"]).lower()
            self.assertIn("which one of the displayed products", text)
        finally:
            os.unlink(path)

    def test_frontend_renders_replies_without_product_cards_for_symptoms(self):
        from app.conversation.response_formatter import format_product_cards
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have sneezing and a runny nose."})
            response = client.post("/chat", json={"message": "What medicine do I take?"})
            text = response.get_json()["messages"][-1]["text"]
            page = client.get("/").get_data(as_text=True)

        self.assertNotIn('class="medicine-grid"', text)
        self.assertIn("text.innerHTML = html;", page)
        # The card formatter itself still renders when a future, explicitly approved
        # feature uses it.
        cards = format_product_cards([{
            "name": "Example", "type": "Tablet", "url": "/p/example",
            "image": "https://example.test/example.jpg", "description": "",
        }])
        self.assertIn('class="medicine-grid"', cards)
        self.assertIn('class="medicine-card"', cards)

    def test_dataset_usage_is_displayed_verbatim_without_age_or_groq_gate(self):
        catalog_path = os.path.join("data", "medicines.json")
        with open(catalog_path, "r", encoding="utf-8") as handle:
            catalog = json.load(handle)
        brufen = next(
            item for item in catalog
            if item.get("name") == "Brufen 120Ml Suspension 100Mg/5Ml"
        )
        self.assertEqual(brufen["usage"], "200-400mg every 4-6 hours")
        self.assertNotIn("dosage", brufen)
        self.assertTrue(all("usage" in item and "dosage" not in item for item in catalog))

        with patch("app.main.generate_conversational_response") as groq:
            with app.test_client() as client:
                response = client.post(
                    "/chat",
                    json={"message": f"What is the dosage of {brufen['name']}?"},
                )
        final_text = html.unescape(response.get_json()["messages"][-1]["text"])
        self.assertIn(brufen["usage"], final_text)
        self.assertIn("not a personalized dosing recommendation", final_text)
        self.assertIn("parent or guardian", final_text.lower())
        self.assertNotIn(AGE_QUESTION, final_text)
        groq.assert_not_called()

    def test_recorded_physician_instruction_is_displayed_verbatim(self):
        with open(os.path.join("data", "medicines.json"), "r", encoding="utf-8") as handle:
            catalog = json.load(handle)
        record = next(
            item for item in catalog
            if "physician" in str(item.get("usage") or "").casefold()
        )
        with app.test_client() as client:
            response = client.post(
                "/chat",
                json={"message": f"What is the dosage of {record['name']}?"},
            )
        final_text = html.unescape(response.get_json()["messages"][-1]["text"])
        self.assertIn(record["usage"], final_text)
        self.assertIn("as directed by physician", final_text.lower())

    def test_missing_catalogue_usage_is_reported_without_guessing(self):
        record = self.catalog_record(usage="")
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([record], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            with patch("app.main.medicine_retriever", retriever):
                with patch("app.main.generate_conversational_response") as groq:
                    with app.test_client() as client:
                        response = client.post(
                            "/chat",
                            json={"message": f"What is the dosage of {record['name']}?"},
                        )
            final_text = html.unescape(response.get_json()["messages"][-1]["text"])
            self.assertIn("record has no usage instructions", final_text)
            groq.assert_not_called()
        finally:
            os.unlink(path)

    def test_dosage_followup_does_not_repeat_symptom_analysis_or_product_cards(self):
        messages = [
            "I have been experiencing diarrhea since last night after eating a burger. "
            "I also felt nauseated shortly after eating it. What should I do?",
            "Can you tell me how much quantity of the medicines should I take?",
        ]
        with app.test_client() as client:
            first = client.post("/chat", json={"message": messages[0]})
            first_text = first.get_json()["messages"][-1]["text"].lower()
            second = client.post("/chat", json={"message": messages[1]})
            second_text = html.unescape(second.get_json()["messages"][-1]["text"]).lower()

        self.assertIn("does not establish the cause", first_text)
        self.assertIn("can’t give a personal dose", second_text)
        self.assertNotIn("patient's age", second_text)
        self.assertNotIn("medicine-grid", second_text)
        self.assertNotIn("catalogue items only", second_text)
        self.assertNotIn("you've been experiencing", second_text)
        self.assertNotIn("vomiting", second_text)

    def test_dosage_followup_resolves_selected_and_switched_catalogue_products(self):
        seeded = MedicineRetriever(os.path.join("data", "medicines.json")).retrieve(
            ["diarrhea", "nausea"], limit=3)
        with app.test_client() as client:
            client.post(
                "/chat",
                json={
                    "message": (
                        "I have diarrhea since last night after eating a burger, "
                        "and felt nauseated shortly after."
                    )
                },
            )
            self._seed_displayed_products(client, seeded)
            client.post(
                "/chat",
                json={"message": "Can you tell me how much of these medicines I should take?"},
            )
            selected = client.post("/chat", json={"message": "the second one"})
            selected_text = html.unescape(selected.get_json()["messages"][-1]["text"])
            with client.session_transaction() as flask_session:
                products = flask_session["displayed_products"]
            self.assertGreaterEqual(len(products), 2)

            first_name = products[0]["name"]
            second_name = products[1]["name"]
            self.assertIn(second_name, selected_text)
            self.assertNotIn(first_name, selected_text)

            first_answer = client.post(
                "/chat",
                json={"message": f"What is the dosage of {first_name}?"},
            )
            first_text = html.unescape(first_answer.get_json()["messages"][-1]["text"])
            self.assertIn(first_name, first_text)
            catalogue = MedicineRetriever(os.path.join("data", "medicines.json"))
            first_record = catalogue.get_product_usage(products[0])
            self.assertIn(first_record["usage"], first_text)
            self.assertNotIn("medicine-grid", first_text)

            repeated = client.post(
                "/chat",
                json={"message": f"How often should I use {first_name}?"},
            )
            repeated_text = html.unescape(repeated.get_json()["messages"][-1]["text"])
            self.assertIn(first_name, repeated_text)
            self.assertNotIn("medicine-grid", repeated_text)

            switched = client.post(
                "/chat",
                json={"message": f"What is the dosage of {second_name}?"},
            )
            switched_text = html.unescape(switched.get_json()["messages"][-1]["text"])
            self.assertIn(second_name, switched_text)
            second_record = catalogue.get_product_usage(products[1])
            self.assertIn(second_record["usage"], switched_text)
            self.assertNotIn(first_name, switched_text)
            self.assertNotIn("medicine-grid", switched_text)

    def test_explicit_unlisted_medicine_is_not_mapped_to_the_only_displayed_product(self):
        product = {
            "name": "Imodium Capsules 2Mg (1 Strip = 10 Capsules)",
            "type": "Capsules",
            "url": "/p/imodium-capsules-10x6s",
            "image": "https://dvago-assets.s3.ap-southeast-1.amazonaws.com/ProductsImages/565/08220.webp",
        }
        with app.test_client() as client:
            with client.session_transaction() as flask_session:
                flask_session["displayed_products"] = [product]
            response = client.post(
                "/chat",
                json={"message": "What is the dosage of UnlistedMedicine for me?"},
            )

        text = html.unescape(response.get_json()["messages"][-1]["text"]).lower()
        self.assertIn("can’t give a personal dose", text)
        self.assertNotIn("imodium", text)

    def test_symptom_keyword_matches_are_not_presented_as_medicine_recommendations(self):
        with app.test_client() as client:
            response = client.post(
                "/chat",
                json={"message": "I have diarrhea. What medicine should I take?"},
            )
        text = html.unescape(response.get_json()["messages"][-1]["text"]).lower()
        self.assertIn("safety checks", text)
        self.assertIn("pharmacist", text)
        self.assertIn("parent or guardian", text)
        self.assertNotIn("200-400mg", text)
        # Oral rehydration solution is given at once; nothing else is suggested before the safety question.
        self.assertEqual(text.count('<article class="consult-medicine-card"'), 1)
        self.assertIn("oral rehydration solution", text)

    def test_groq_cannot_invent_or_change_catalogue_usage(self):
        record = self.catalog_record()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([record], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            with patch("app.main.medicine_retriever", retriever):
                with patch("app.main.groq_is_enabled", return_value=True):
                    with patch(
                        "app.main.generate_conversational_response",
                        return_value="Take 500 mg every 8 hours.",
                    ) as groq:
                        with app.test_client() as client:
                            response = client.post(
                                "/chat",
                                json={"message": f"What is the dosage of {record['name']}?"},
                            )
            final_text = html.unescape(response.get_json()["messages"][-1]["text"])
            self.assertIn(record["usage"], final_text)
            self.assertNotIn("500 mg every 8 hours", final_text)
            groq.assert_not_called()
        finally:
            os.unlink(path)

    def test_dosage_questions_do_not_bypass_current_or_prior_emergency_signals(self):
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have chest pain."})
            followup = client.post(
                "/chat",
                json={"message": "How much medicine should I take?"},
            )
        followup_text = html.unescape(followup.get_json()["messages"][-1]["text"]).lower()
        self.assertIn("emergency care now", followup_text)
        self.assertNotIn("patient's age", followup_text)

        with app.test_client() as client:
            client.post("/chat", json={"message": "I have chest pain."})
            followup = client.post(
                "/chat",
                json={
                    "message": (
                        "I need to correct that: I do not have chest pain. "
                        "How much medicine should I take?"
                    )
                },
            )
        followup_text = html.unescape(followup.get_json()["messages"][-1]["text"])
        self.assertIn("can’t give a personal dose", followup_text.lower())
        self.assertNotIn(AGE_QUESTION, followup_text)
        with client.session_transaction() as flask_session:
            self.assertEqual(flask_session["symptom_context"]["symptom_status"]["chest pain"], "negated")

    def test_negated_overdose_is_not_escalated(self):
        self.assertTrue(is_possible_overdose("I accidentally took extra tablets."))
        self.assertTrue(is_possible_overdose("I took an extra tablet."))
        self.assertFalse(is_possible_overdose("I did not take too much medicine."))

    def test_catalogue_usage_needs_no_added_verification_metadata(self):
        record = self.catalog_record()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([record], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            product = {
                "name": record["name"],
                "type": record["@type"],
                "url": record["url"],
                "image": record["image"],
            }
            result = retriever.get_product_usage(product)
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["usage"], record["usage"])

            with open(path, "w", encoding="utf-8") as handle:
                json.dump([record, dict(record, usage="A conflicting usage entry")], handle)
            ambiguous = MedicineRetriever(path).get_product_usage(product)
            self.assertEqual(ambiguous["status"], "ambiguous_product")
        finally:
            os.unlink(path)

    def test_usage_lookup_keeps_strength_and_formulations_separate(self):
        tablet_200 = self.catalog_record()
        tablet_400 = self.catalog_record(
            name="Example 400 mg Tablets",
            url="/products/example-400-tablets",
            image="https://example.test/example-400-tablets.jpg",
            usage="Take one tablet by mouth once daily",
        )
        suspension = self.catalog_record(
            name="Example 100 mg/5 ml Suspension",
            **{
                "@type": "Suspension",
                "url": "/products/example-suspension",
                "image": "https://example.test/example-suspension.jpg",
                "usage": "Take 5 ml by mouth twice daily",
            },
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([tablet_200, tablet_400, suspension], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            for record in (tablet_200, tablet_400, suspension):
                identity = {
                    "name": record["name"],
                    "type": record["@type"],
                    "url": record["url"],
                    "image": record["image"],
                }
                result = retriever.get_product_usage(identity)
                self.assertEqual(result["status"], "available")
                self.assertEqual(result["usage"], record["usage"])
        finally:
            os.unlink(path)

    def test_catalogue_usage_keeps_general_and_physician_instructions_verbatim(self):
        base = self.catalog_record()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump([
                dict(base, name="General Product", usage="Administered by healthcare professional"),
                dict(base, name="No Usage Product", usage=""),
                dict(base, name="Physician Product", usage="Use as directed by physician"),
            ], handle)
            path = handle.name
        try:
            retriever = MedicineRetriever(path)
            base_identity = {"type": "Tablet", "url": base["url"], "image": base["image"]}
            general = retriever.get_product_usage(dict(base_identity, name="General Product"))
            self.assertEqual(general["usage"], "Administered by healthcare professional")

            missing = retriever.get_product_usage(dict(base_identity, name="No Usage Product"))
            self.assertEqual(missing["status"], "missing_usage")

            physician = retriever.get_product_usage(dict(base_identity, name="Physician Product"))
            self.assertEqual(physician["usage"], "Use as directed by physician")
        finally:
            os.unlink(path)

    def test_symptom_reports_never_show_catalogue_cards(self):
        with app.test_client() as client:
            first = client.post("/chat", json={"message": "I have fever and diarrhea"})
            first_text = first.get_json()["messages"][-1]["text"]
            second = client.post("/chat", json={"message": "I also have diarrhea"})
            second_text = second.get_json()["messages"][-1]["text"]
        # Only oral rehydration solution, once: the start of every diarrhoea treatment.
        self.assertEqual(first_text.count('<article class="consult-medicine-card"'), 1)
        self.assertIn("Oral rehydration solution", first_text)
        self.assertEqual(second_text.count("medicine-grid"), 0)

    def test_get_and_post_chat_routes_share_dosage_intake(self):
        with app.test_client() as client:
            response = client.get(
                "/?reset=1&query=How%20much%20medicine%20should%20I%20take%3F"
            )
        self.assertEqual(response.status_code, 200)
        expected = "I can’t give a personal dose.".encode("utf-8")
        self.assertIn(expected, response.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
