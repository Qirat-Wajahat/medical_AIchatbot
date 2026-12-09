# System Architecture

## Overview

The application is a synchronous Flask web app. `app_flask.py` owns the routes, session state, request routing, and response orchestration. Jinja templates and browser JavaScript provide the chat UI. Python service modules handle symptom analysis, medicine-intent checks, catalogue retrieval, product-card formatting, and optional Groq requests.

```mermaid
flowchart TD
    Browser[Browser templates and JavaScript] -->|POST /chat| Flask[Flask routes and session orchestration]
    Flask --> Routing{Message type}
    Routing -->|Greeting| Greeting[Local greeting]
    Routing -->|Medicine intent| Medicine[Local medicine and overdose handling]
    Routing -->|Other message| Analyzer[Deterministic symptom analyzer]
    Analyzer --> Safety[Emergency and evidence checks]
    Safety --> Followup[Deterministic follow-up questions]
    Safety --> Retriever[MedicineRetriever]
    Retriever --> Catalogue[data/medicines.json]
    Analyzer --> Reply[Local response assembly]
    Followup --> Reply
    Retriever --> Reply
    Reply --> LLM{Groq enabled?}
    LLM -->|Yes| Groq[External Groq API]
    LLM -->|No or failure| Final[Application-controlled response]
    Groq --> Final
    Medicine --> Final
    Greeting --> Final
    Final --> Browser
```

## Components

| Component | Responsibility |
|---|---|
| `app_flask.py` | `/` and `/chat` routes, session state, intent routing, deterministic follow-up selection, emergency priority, response assembly, optional LLM coordination. |
| `services/symptom_analyzer.py` | Alias and pattern-based extraction of confirmed, negated, suspected, and emergency symptoms, plus selected timing and sequence context. |
| `services/medicine_context.py` | Medicine-intent and overdose checks, plus patient-context parsing helpers. Some context helpers are not wired into the active medicine flow. |
| `services/medicine_retriever.py` | Loads the product catalogue, builds an in-process symptom-token index, retrieves product matches, and resolves exact usage records. |
| `services/response_formatter.py` | Escapes product data and creates product-card HTML. |
| `services/groq_responder.py` | Makes an optional synchronous HTTP request to Groq and cleans the generated message. |
| `models/disease_predictor.py` | Legacy scenario-file parser/retriever; not a trained disease model and not used by the active response path. |
| `utils/preprocessing.py` | NLTK text preprocessing helper; initialized at app import but not called by active symptom analysis. |
| `templates/base.html`, `templates/index.html` | Browser layout, chat display, JSON request/response behavior. |
| `wsgi.py` | Exposes the Flask app as `application` for WSGI hosting. |

## Data loading and session state

`MedicineRetriever` loads `data/medicines.json` and builds its token index during application initialization. Each server process has its own in-memory copy. `DiseasePredictionModel` also parses `data/scenarios.txt` at startup, and `TextPreprocessor` checks NLTK resources; neither is used in the active response path.

Flask's default session stores recent chat history, symptom messages, structured symptom status, asked follow-ups, and displayed product identities in a signed client-side cookie. There is no server-side session database. The chat history is capped at 30 messages, and the active symptom-history list at 12. Cookie signing protects integrity but does not encrypt the contents.

Production workers must use a consistent, strong `FLASK_SECRET_KEY`. Concurrent turns from the same browser may race because each request may be based on the same prior cookie; independent sessions are isolated by their cookies.

## External service and safety boundary

When enabled, the active symptom-response path sends recent user messages and structured symptom context to Groq. There is no separate health-topic keyword gate. The Groq call is synchronous and may block the serving request up to the configured timeout (3–30 seconds, default 15).

Application code remains responsible for safety instructions, product selection, cards, and recorded usage text. However, the current symptom route still calls Groq after identifying an emergency signal. The warning remains application-controlled, but provider delay can delay delivery.

## Deployment and PDC

The repository includes Gunicorn as a dependency and exposes `wsgi:application`, but it does not configure production worker counts. No app-level thread pool, multiprocessing orchestration, asynchronous Python I/O, shared cache, or distributed queue is configured. A WSGI server may provide request concurrency when deployed with appropriate settings; see [Project Workflow](./PROJECT_WORKFLOW.md).

