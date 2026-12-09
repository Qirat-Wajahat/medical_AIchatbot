# Project Workflow and PDC Status

## User-message workflow

```mermaid
flowchart TD
    UI[Browser chat form] -->|POST /chat JSON| Route[Flask route]
    Route --> Session[Load signed-cookie session]
    Session --> Greeting{Greeting?}
    Greeting -->|Yes| LocalGreeting[Local greeting]
    Greeting -->|No| Intent{Medicine intent or overdose?}
    Intent -->|Overdose| Urgent[Local urgent response]
    Intent -->|Medicine question| MedCheck[Check current conversation emergency signals]
    MedCheck -->|Emergency| Urgent
    MedCheck -->|Otherwise| Product[Resolve product and recorded catalogue data]
    Intent -->|Normal message| History[Update recent symptom history]
    History --> Analyze[Deterministic symptom analysis]
    Analyze --> Safety{Emergency signal?}
    Safety -->|Yes or suspected| EmergencyText[Application-controlled warning]
    Safety -->|No| Match[Retrieve catalogue matches if evidence allows]
    Analyze --> Followup[Choose deterministic follow-up questions]
    EmergencyText --> Compose[Compose local reply]
    Match --> Compose
    Followup --> Compose
    Compose --> LLM{Groq enabled?}
    LLM -->|Yes| Groq[Synchronous external Groq call]
    LLM -->|No or failure/rejected| Final[Use local reply]
    Groq --> Validate[Validate generated text]
    Validate -->|Accepted| Final
    Final --> Append[Update session and append response]
    LocalGreeting --> Append
    Urgent --> Append
    Product --> Append
    Append --> JSON[Return chat history JSON]
    JSON --> UI
```

1. `templates/base.html` sends browser messages to `POST /chat`; `/` also supports a `query` parameter.
2. Flask appends each user turn to session history. Greetings return locally.
3. Medicine-intent and possible-overdose checks run before ordinary symptom processing. Medicine handling checks existing emergency context and resolves exact catalogue records where possible.
4. Normal messages are analyzed with prior structured context. Later corrections can update symptom status.
5. Emergency signals block catalogue retrieval. Otherwise the app can retrieve product matches when evidence is sufficient, and selects up to two rule-based follow-up questions.
6. The app makes a local response. If Groq is enabled, it waits synchronously for optional wording, validates it, and falls back to local text if needed. Application safety text and catalogue cards remain outside the LLM message.
7. Flask returns the full chat history as JSON, and the browser renders the latest bot response.

**Current limitation:** normal symptom turns still call Groq after the app detects an emergency. This may delay warning delivery. Bypassing Groq for emergency turns is proposed, not implemented.

## PDC: implemented versus proposed

| Concept | Status | What is present |
|---|---|---|
| In-memory catalogue index | **Implemented** | `MedicineRetriever` builds a local token index when initialized. |
| WSGI entry point | **Implemented** | `wsgi.py` exports `application`; Gunicorn is declared as a dependency. |
| Production worker pool | **Not configured** | No worker count or production Gunicorn configuration is included. |
| Application thread pool | **Not implemented** | No Python executor/thread pool in the request workflow. |
| Application multiprocessing | **Not implemented** | No process pool or process orchestration in app code. A WSGI server could run multiple worker processes when deployed. |
| Async Python I/O | **Not implemented** | Groq uses blocking `urlopen`; Flask routes are synchronous. Browser-side async `fetch` is not async server execution. |
| Distributed task processing | **Not implemented** | No Redis, Celery, broker, distributed cache, database, or inter-host worker system. Groq being remote does not itself make the app distributed. |
| Load benchmark | **Exploratory only** | A short local threaded Werkzeug test was run, but no committed repeatable benchmark harness or WSGI worker comparison exists. |

### Practical PDC assessment

The main stages of one turn are ordered: catalogue lookup depends on symptom extraction, and follow-up questions depend on structured symptom state. Both local tasks are short, so adding a per-request thread pool is not justified by current measurements.

The realistic first PDC experiment is serving independent user requests with a measured production WSGI worker configuration. Processes can run Python work across cores but duplicate runtime/catalogue state. Bounded threads may overlap blocking Groq waits but do not generally accelerate CPU-bound Python work under the GIL. Multi-host distributed services, Redis, and Celery are not justified unless a measured workload or requirement needs them.

## Local performance measurements

Collected on Windows 11, Python 3.14.0, Flask 3.1.3, NLTK 3.10.3, and 8 reported logical processors, with Groq disabled:

| Measurement | Result |
|---|---:|
| Cold process plus `import app_flask`, 5 runs | Median 6.10 s; observed range 5.91–7.19 s |
| `app_flask.analyze_symptoms`, 300 calls | Median 9.82 ms; p95 13.01 ms |
| Catalogue retrieval, 1,000 calls | Median 8.71 ms; p95 12.44 ms |
| Local threaded Werkzeug, 1 client / 10 requests | 32.08 requests/s; median 26.38 ms; p95 34.87 ms; 0 errors |
| Local threaded Werkzeug, 5 clients / 50 requests | 41.34 requests/s; median 99.29 ms; p95 152.79 ms; 0 errors |
| Local threaded Werkzeug, 10 clients / 100 requests | 35.28 requests/s; median 236.46 ms; p95 319.01 ms; 0 errors |
| Local threaded Werkzeug, 20 clients / 200 requests | 39.65 requests/s; median 405.97 ms; p95 591.52 ms; 0 errors |

The concurrent test used an in-process loopback Werkzeug server with `threaded=True`, independent cookie jars, and ten sequential turns per client. It was one short run per load level, not a production-server comparison or sustained stress test. Memory, CPU utilization, live Groq latency, speedup, and parallel efficiency were not measured. No serial-versus-parallel result is claimed.

Earlier historical figures (startup around 12.1 seconds, memory around 413.9 MiB, analysis median 5.61 ms, and retrieval median 0.092 ms) were not measured in this run and cannot be compared without reproducing their setup.

## Recommended next steps

1. Add a repeatable, synthetic load-test harness and preserve raw results.
2. Make emergency responses bypass the optional Groq call, then test that behavior.
3. Profile startup and the unused 32.3 MB scenario parsing/NLTK initialization before scaling worker count.
4. Compare one and several production WSGI workers on a supported host, recording p50/p95, throughput, errors, CPU, and per-process memory over repeated runs.
5. Separately test bounded threads with a fixed-delay Groq mock if network wait becomes a measured bottleneck.
6. Consider async or distributed infrastructure only if simpler options fail a measured requirement.

## Automated tests

`test_chatbot.py` uses `unittest` and Flask's test client. The final validation run passed all 48 tests. Coverage includes symptom status and corrections, emergency/overdose handling, follow-ups, catalogue filtering and usage, session isolation, frontend output, and mocked Groq behavior. Tests do not call live Groq and do not establish clinical validity or production scalability.

