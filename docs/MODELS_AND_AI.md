# Models and AI

## What powers the active chatbot

The active chatbot combines two distinct approaches:

1. **Deterministic application logic** extracts recognized symptom mentions, tracks their status, checks emergency phrases, selects follow-up questions, and finds catalogue matches.
2. **Optional Groq language model** generates conversational wording and can choose among eligible follow-up questions. The app supplies structured symptom facts and validates every returned choice.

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

`services/groq_responder.py` sends bounded HTTPS chat-completions requests to Groq using Python's `urllib.request.urlopen`. It is enabled when `GROQ_API_KEY` is present and `GROQ_LLM_ENABLED` is truthy (default enabled if the API key is configured). `GROQ_LLM_ENABLED=0` disables it. The timeout defaults to 15 seconds and is clamped between 3 and 30 seconds. Structured calls have bounded retries.

`services/ai_reasoning.py` is the validation boundary for Groq-assisted clinical reasoning. Groq takes part in three decisions, and each result carries `provider` (groq or deterministic), `status` (validated, invalid or fallback) and `groq_outcome` (ok, disabled, timeout, connection_error, http_401_authentication, http_429_rate_limited, http_5xx_server, invalid_json, busy_or_circuit_open, ...). HTTP 200 alone is never treated as success: every response is checked against a schema, and output that fails is reported as `invalid` and not used.

1. **Understanding the message.** Symptoms said in other words, negations, uncertainty, duration, course and severity that the rules missed are merged into the consultation (marked `src: "ai"`, and the patient is told "tell me if I got that wrong"). Groq can add but never remove what the patient said; disagreements keep the rules' reading and are recorded. A warning sign that only Groq noticed is marked *unclear*, so the patient is asked about it; Groq never declares or rules out an emergency. One-word answers ("No", "Same", "38.5") are read by the rules without a Groq call.
2. **Choosing the next question.** Groq picks among the questions the engine says are eligible, or skips optional ones. Required warning-sign, medicine-safety and protocol questions cannot be skipped.
3. **Reviewing the evidence.** For each explanation the clinical rules retrieved, Groq rates the fit and lists supporting and contradicting facts, which must be copied from the patient's recorded facts; anything else is dropped. Its short summary may not name medicines, rank causes or contain doses. The recommended next step shown always comes from the rules; Groq's can only make it more cautious. The card's footer says whether the review was Groq-validated, invalid, or rules-only.

The trace of each turn (`session["ai_reasoning_trace"]`) records the status, outcome and what Groq changed. Limits observed on 2026-12-13: on the free tier (8,000 tokens per minute) a quick consultation can exhaust the budget, giving `http_429_rate_limited`, and the model sometimes returns malformed or renamed JSON (`json_validate_failed` or failed validation). The evidence review is retried once when its output is invalid.

The consultation shows medicine information first, as one card per ingredient that the matched care protocol lists: an example product's photo, the product and generic name, what it is used for, a "check first" line, key cautions and a link to the product page. `data/clinical/product_examples.json` pins one exact single-ingredient catalogue product per ingredient (checked at load time); the photo is served by this app at `/product-image/<ingredient>` because the catalogue's regional image host reset browser connections on some networks. Products are examples, not brand recommendations, and a medicine marked Avoid gets no product photo. Doses are shown only from a clinician-approved protocol draft, labelled as awaiting clinician authorization.

### Beyond the rules: Groq as the general physician's fallback (added 2026-12-14)

The rules cover common symptoms with reviewed patterns. Groq now covers what they cannot, always after the rules' emergency checks and always labelled as AI-written:

4. **Messages the rules cannot read** (`open_reply`). Unknown symptoms (eye, tooth, skin, sleep...), unusual wording, Roman Urdu and non-health messages get a Groq reply instead of "I'm not sure I understood". While Groq is asking questions the conversation stays with it (`session["open_consult"]`, at most 8 turns); a symptom the rules screen for danger (fever, cough, chest pain, vomiting, headache...) hands the conversation back to the rules. If Groq fails mid-conversation the patient is told so, rather than answered out of context.
5. **Symptoms with no clinical pattern** (`explain_uncovered_symptoms`). The card lists possible causes, self-care and when to see a doctor, written by Groq.
6. **Medicines for every possible condition** (`suggest_medicines` + `consultation.add_ai_medicines`). When no reviewed protocol lists medicines, Groq names the generic medicines and Pakistani brands a general physician would usually consider. The app then decides how each is shown: known ingredients go through `clinical_knowledge.check_ingredient` (allergies, age, pregnancy, interactions, the dengue NSAID rule); prescription-only medicines are shown as "Prescription only: a doctor decides"; ingredients outside the medicine database are shown as "Ask a pharmacist first". The product photo comes from the catalogue (`product_examples.find_catalogue_product`), served at `/product-image/c<row>`. Doses are never shown.

All Groq free text passes `ai_reasoning.safe_sentences`, which removes sentences with doses, instructions to take a named medicine, brand names or diagnosis claims, and replies that talk about the request ("json", "payload") are rejected. Model output with renamed or nested fields is normalised before validation.

**Model chain.** Each Groq model has its own free-tier quota (100 requests a day and 8,000 tokens a minute on this account). `GROQ_MODEL` (default `openai/gpt-oss-120b`) is tried first, then `GROQ_FALLBACK_MODELS` (default `qwen/qwen3.8-27b,openai/gpt-oss-20b`); a model that answers 429 is skipped until its quota resets (at most an hour, then retried). Consultation-card results are cached per input, so re-showing the chat does not call Groq again.

Run `python groq_diagnostic.py` to check key loading, list-model access, and a harmless structured request. The script prints sanitized provider error bodies and correlation headers for its fixed, non-patient prompts. Runtime application logs report categorized status, provider error type/code, model, endpoint and request ID, but omit error text and request content to avoid logging patient information. The adapter sends an explicit `AnnaBalla/1.0` User-Agent; this avoids the Cloudflare 1010 block observed with Python's default `urllib` signature.

The Flask app stores bot turns under role `bot`, while the Groq adapter accepts `user` and `assistant`. Therefore prior bot messages are filtered out; recent user messages and the structured context are what can reach Groq.

There is **no separate health-topic keyword gate** in the active request path. Any non-greeting, non-medicine message that reaches normal symptom processing may be sent when Groq is enabled. Direct identifiers are not added to the structured reasoning payload, and user text may still include sensitive health information; enabling Groq sends eligible content to an external provider.

## Safety and latency limitation

Deterministic emergency instructions and catalogue cards are assembled by the app and remain authoritative. Confirmed or suspected emergency turns bypass Groq, and the external provider cannot downgrade an emergency or replace the local safety instruction. API failure therefore cannot disable emergency protection.

