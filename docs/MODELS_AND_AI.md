# Models and AI

## What powers the active chatbot

The active chatbot combines two distinct approaches:

1. **Deterministic application logic** extracts recognized symptom mentions, tracks their status, checks emergency phrases, selects follow-up questions, and finds catalogue matches.
2. **Optional Groq language model** generates conversational wording for the normal symptom-response path. The app supplies structured symptom facts and validates the returned text before using it.

The LLM is not the symptom classifier, does not select product records, and does not provide recorded medicine usage. Those functions remain application-controlled.

## Symptom analysis is rule-based

`services/symptom_analyzer.py` uses a fixed symptom alias dictionary and regular expressions. It can classify recognized mentions as confirmed, negated, or suspected; capture selected duration/food context; retain sequence across turns; and identify configured emergency signals.

This is not a trained model and cannot recognize arbitrary medical language reliably. The code does not calculate disease probabilities or infer a diagnosis. `services/medicine_retriever.py` performs catalogue token matching; its matches are not disease predictions.

## Legacy model files and utilities

- `models/disease_model.pkl` and `models/vectorizer.pkl` exist in the repository but are not loaded by current Python request code.
- Despite its name, `models/disease_predictor.py` does not train or run a disease classifier. It parses `data/scenarios.txt` and provides a legacy follow-up retrieval helper. The active chat route does not use its retrieved lines.
- `utils/preprocessing.py` contains an NLTK cleaner/tokenizer/stopword/lemmatizer. An instance is initialized at application import, but active symptom analysis does not call its preprocessing methods.

These components should not be described as active disease-model inference.

## Groq integration

`services/groq_responder.py` sends an HTTPS chat-completions request to Groq using Python's blocking `urllib.request.urlopen`. It is enabled when `GROQ_API_KEY` is present and `GROQ_LLM_ENABLED` is truthy (default enabled if the API key is configured). `GROQ_LLM_ENABLED=0` disables it. The timeout defaults to 15 seconds and is clamped between 3 and 30 seconds.

The adapter:

- Provides a system prompt requiring short JSON output with one `message` field.
- Sends up to 12 recent recognized user/assistant entries and structured application facts.
- Cleans the generated string; the application applies additional checks and falls back to local wording if the result is rejected or unavailable.
- Does not provide catalogue product usage, dosage calculations, or product-card content.

The Flask app stores bot turns under role `bot`, while the Groq adapter accepts `user` and `assistant`. Therefore prior bot messages are filtered out; recent user messages and the structured context are what can reach Groq.

There is **no separate health-topic keyword gate** in the active request path. Any non-greeting, non-medicine message that reaches normal symptom processing may be sent when Groq is enabled. User text may include sensitive health information; enabling Groq sends eligible content to an external provider.

## Safety and latency limitation

Deterministic emergency instructions and catalogue cards are assembled by the app, not trusted to the LLM. The current symptom flow nevertheless calls Groq after determining an emergency signal, so a slow provider may delay the already-determined warning.

**Proposed, not implemented:** bypass Groq for confirmed or suspected emergency turns and add tests asserting no LLM call occurs in those cases. This documentation task does not change application behavior.

