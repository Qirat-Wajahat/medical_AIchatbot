# Datasets and Data Files

## Medicine product catalogue

`data/medicines.json` is a JSON list of product records. The audited copy contains 3,245 records and is approximately 2.46 MB. Fields used by the application include:

| Field | Role |
|---|---|
| `name`, `@type` | Product identity and form/type. |
| `symptoms` | Text metadata used to build the retriever's token index and find catalogue matches. |
| `disease` | Descriptive product metadata; it is not used as a model label in active disease inference. |
| `usage` | Stored usage text returned for an identified catalogue record. It is not personalized or calculated. |
| `image`, `url` | Product-card image and catalogue link. |
| `description`, `offers` | Display/product metadata where available. |

`services/medicine_retriever.py` matches confirmed symptoms against symptom metadata using token overlap. It filters products without a valid HTTP(S) image URL and excludes several antibiotic-name markers by default. A match means catalogue metadata overlapped; it does not establish suitability, diagnose a condition, or prescribe treatment.

Usage lookup resolves the selected product to an unambiguous original row and returns that row's `usage` value verbatim. Missing or ambiguous usage is not guessed. The app presents this as catalogue information, not individualized dosing advice.

## Scenario dialogues

`data/scenarios.txt` is approximately 32.3 MB and contains 50,000 scenario headers in the audited repository. `models/disease_predictor.py` parses the file at application initialization and can rank dialog snippets by token overlap.

The active chat route does not call the scenario retrieval function or render its output. Current follow-up questions are chosen by deterministic rules in `app_flask.py`. The scenario file is not a validated clinical dataset and is not used to train or run a disease classifier.

## Pickle artifacts

`models/disease_model.pkl` and `models/vectorizer.pkl` are present but no active Python request code loads them. Their presence does not indicate that the current chatbot performs trained-model inference. Their provenance and intended compatibility should be established before considering removal.

## Storage and privacy

The application has no database configured. Chat and symptom context are stored in Flask's signed client-side session cookie rather than in a server-side data store. Cookie signing does not encrypt its contents.

If Groq is enabled, recent eligible user messages and structured symptom context may be sent to the external API. Do not use real or sensitive patient text for performance experiments; use synthetic messages.

