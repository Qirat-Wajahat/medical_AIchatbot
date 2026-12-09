# PDC Analysis: Anna Balla

## Scope and status

This is a source-based audit and proposal only. No PDC implementation or benchmark was run, no application source was changed, and no performance measurements are claimed. Features in this document are classified as:

- **Existing**: present in the audited code.
- **Proposed**: recommended for a later, separately tested change.
- **Implemented**: reserved for work that is actually completed and verified; none of the proposed PDC work is implemented by this audit.

The audit covers the Flask routes, service and model modules, templates and browser code, data files, dependencies, tests, and WSGI entry point. The repository already had unrelated modified and untracked files when inspected; they were left unchanged.

## Current architecture

Anna Balla is a synchronous Flask application. The browser sends messages to `POST /chat` using `fetch`; `GET /` renders the page and also supports a query-string fallback. A WSGI entry point exists, but no production server configuration is present in the repository.

### Request flow

1. **Existing — Request entry:** `POST /chat` parses the JSON body, rejects an empty message, ensures welcome/session state, and calls the turn processor. The browser waits for the full response before appending the returned bot message.
2. **Existing — Session and greeting:** The turn processor appends the user message to Flask session history. Greetings return a local reply without analysis or a Groq request.
3. **Existing — Medicine-intent path:** Medicine questions and possible overdose language are checked first. This path re-analyzes stored and current symptom context for emergency signals. Overdose and emergency cases return local safety text; exact-product usage is obtained from the catalogue.
4. **Existing — Symptom path:** Other messages are added to a bounded symptom-message history. The symptom analyzer merges that history with prior structured context and determines confirmed, negated, suspected, and emergency symptoms, timing, sequence, and clusters.
5. **Existing — Safety and catalogue:** Emergency signals prevent catalogue retrieval. Otherwise, when the evidence threshold is met, the medicine retriever searches its in-memory token index. Follow-up questions and a deterministic fallback response are composed from the structured result.
6. **Existing — Optional external call:** If enabled by configuration and an API key, the app sends recent conversation turns and structured facts to Groq using blocking `urllib.request.urlopen`. It validates the returned text and preserves application-generated safety instructions and catalogue cards. On failure it uses the local response.
7. **Existing — Response:** Session context and chat history are updated, with chat history limited to 30 entries. The route returns the full history as JSON; the front end renders the last bot message.

`GET /?query=...` uses the same turn processing synchronously before rendering HTML. The normal browser UI uses `/chat`.

### Runtime and data facts

| Area | Audited finding |
|---|---|
| Flask and deployment | Flask routes live in [app_flask.py](./app_flask.py). [wsgi.py](./wsgi.py) exports `application`; `requirements.txt` lists Gunicorn, but the repository has no Gunicorn configuration. |
| Symptom reasoning | [services/symptom_analyzer.py](./services/symptom_analyzer.py) uses deterministic regular-expression and alias matching; it is not an ML inference call. |
| Medicine matching | [services/medicine_retriever.py](./services/medicine_retriever.py) loads the catalogue and builds a token search index at application import. The audited catalogue has 3,245 rows and is about 2.46 MB. |
| Scenario data | [data/scenarios.txt](./data/scenarios.txt) is about 32.3 MB and contains 50,000 scenario headers. The predictor reads, splits, tokenizes, and retains scenario samples during application initialization. |
| Scenario use | The scenario follow-up helper is wrapped by `_render_style_followups`, but that wrapper has no call site in the active request path. Thus the current route pays initialization cost for scenario data it does not use. |
| NLP preprocessing | `TextPreprocessor` is initialized globally, and initialization checks/downloads NLTK resources. The active chat route does not call the instance's preprocessing methods. |
| Legacy artifacts | The disease predictor documents itself as a style-only scenario retriever and does not load the `.pkl` model artifacts. Its legacy disease loader expects symptom lists, whereas catalogue rows have symptom strings; it does not provide active model inference. |
| Groq | [services/groq_responder.py](./services/groq_responder.py) performs one synchronous network request per eligible symptom turn when enabled. Its configured timeout is clamped to 3–30 seconds (default 15); no async client, connection pool, or request-level timing instrumentation was found. |
| Dependencies | Declared dependencies are Flask, NLTK, Gunicorn, and python-dotenv. There is no declared Redis, Celery, async HTTP client, load-testing framework, or server-side session store. |
| Tests | [test_chatbot.py](./test_chatbot.py) is a `unittest`-based component/integration suite. Groq tests mock the network. No load or performance benchmark suite is present. |
| Session state | Conversation and structured context are stored in Flask's default signed-cookie session. There is no server-side session database or shared mutable conversation store. |

These are repository facts, not runtime performance measurements. File sizes and row/header counts were inspected; startup duration, memory use, response latency, and throughput were not measured.

## What executes sequentially?

| Operation | Work type | Dependency / concurrency observation |
|---|---|---|
| Request validation and session load | Small local work | Required before a turn can be classified. |
| Turn classification and emergency checks | Small CPU-bound deterministic work | Must precede any catalogue display or optional language-model work. Medical state from earlier turns is merged in order; turns cannot be independently merged without preserving correction semantics. |
| Symptom analysis over recent turns | CPU-bound, likely small per request | The current history is short, but alias and clause matching is serial. No substantial per-request parallel workload is evident. |
| Catalogue retrieval | Local CPU and memory reads | Depends on confirmed symptoms and the emergency/evidence gate. The catalogue and token index are process-local and read-only during normal requests. |
| Follow-up selection and fallback composition | Local CPU | Depends on structured symptom state; question selection also depends on topics already asked. |
| Groq call | I/O-bound, external wait | Depends on the conversation and application-verified context. `urlopen` blocks the request worker until response or timeout. |
| HTML/JSON response and session update | Local work | Depends on the selected final response and current request's session. |

Some computations after structured analysis (for example catalogue retrieval and follow-up selection) are logically independent of each other, but both are short local operations and their outputs are joined before response generation. A thread pool for this fan-out is a hypothesis to benchmark, not an assumed speedup. The likely useful concurrency is across independent user requests while one request waits on Groq.

## Likely bottlenecks and opportunities

### 1. Synchronous Groq wait

**Existing.** The Groq call is the clearest per-turn latency source when enabled. It is network-bound and can occupy a WSGI worker for up to the configured timeout. The deterministic emergency instruction is constructed before the Groq call, but the ordinary symptom path still calls `_add_groq_response` for an emergency analysis. A timeout or slow service can therefore delay delivery of an already-known emergency instruction. This must be corrected and tested before any concurrency optimization.

### 2. Unused startup work

**Existing.** Startup reads and parses the 32.3 MB scenarios file into 50,000 blocks, although the active route never calls the scenario follow-up wrapper. Startup also constructs a text preprocessor that checks/downloads NLTK resources, although its methods are not used in the active route. This can increase cold-start time, memory, and per-worker initialization cost. Measure first, then remove or defer only after checking all call sites and retaining any intended compatibility behavior.

### 3. Multi-user request handling

**Existing.** The repository supplies a WSGI entry point and declares Gunicorn, but does not choose worker count or worker class. A production WSGI server can run multiple worker processes; threads can allow a worker to accept other I/O-waiting requests while a Groq call blocks. These improve capacity under concurrent requests, not necessarily the latency of one local symptom-analysis operation. Worker count and thread count need hardware- and workload-specific measurement.

### 4. Local matching and caching

**Existing.** Medicine data is loaded once per Python process and a search index is built at startup. This is already a useful process-local cache. The catalogue is only a few megabytes and lookup is indexed; adding Redis or response caching has no demonstrated value. Repeated symptom processing is bounded by the current history and is unlikely to dominate Groq wait without profiling.

### 5. CPU-bound processing

**Existing.** The active request uses regular expressions, token-set operations, and a short ranked catalogue search rather than a large CPU-heavy model. The checked-in pickle files are not loaded by the current predictor. Python threads are unlikely to accelerate these CPU tasks materially because of the GIL; processes can execute Python CPU work on multiple cores, but the current per-request CPU workload may be too small to justify additional workers unless the benchmark shows otherwise.

## PDC concept assessment

- **Proposed — Multiprocess request serving:** The most defensible PDC foundation. Run the existing WSGI application with a measured number of production workers. Separate processes can execute requests in parallel on multiple cores and isolate failures. This demonstrates process-level parallelism; it is not, by itself, distributed computing across machines.
- **Proposed — Bounded thread-based request concurrency:** Compare a WSGI threaded worker against synchronous workers, particularly when Groq is enabled and blocking. This is request-level I/O concurrency; it should be bounded to avoid unbounded external API calls and memory pressure.
- **Not recommended initially — Per-request `ThreadPoolExecutor`:** Current local stages are small, and analysis dependencies are sequential. Test only if instrumentation shows enough independent local work to exceed scheduling overhead. Do not parallelize emergency checks, alter turn ordering, or let optional work gate safety output.
- **Not recommended initially — Async rewrite:** The blocking Groq call is a valid async-I/O candidate, but changing only a Flask view to `async` does not automatically make the deployment non-blocking or increase WSGI capacity. First measure the simpler WSGI process/thread options. Consider an async HTTP client and an ASGI-compatible architecture only if measured worker exhaustion remains important.
- **Not recommended — Celery/task queue:** The user waits for a response in the same request; there are no long-running offline jobs, durable task results, or independent batch jobs. A queue would add operational failure modes without solving a demonstrated problem.
- **Not recommended initially — Redis/distributed cache:** The catalogue and index are static, small, and already loaded per process. Cookie-based session state does not currently require shared server-side storage. Revisit only if multi-host operation, cross-worker mutable state, global rate limiting, or measured cache pressure creates a concrete need.
- **Proposed — Caching hygiene:** Keep the existing immutable per-process catalogue/index. Measure and remove/defer unused startup resources before adding a new cache. Avoid caching health-message outputs unless privacy, correctness, invalidation, and measurable reuse are established.

## Baseline conclusion

The application is a sequential request pipeline with a blocking optional remote call, process-local read-only data, and cookie-backed conversation state. The best first PDC experiment is controlled multi-user load testing of a safety-corrected application under a production WSGI server, comparing process and bounded-thread configurations. Real distributed services are an optional later scale-out exercise, not a requirement for the current single-repository, file-backed application.

See [PDC_ARCHITECTURE.md](./PDC_ARCHITECTURE.md), [PDC_IMPLEMENTATION_ROADMAP.md](./PDC_IMPLEMENTATION_ROADMAP.md), [PDC_BENCHMARKING_PLAN.md](./PDC_BENCHMARKING_PLAN.md), and [PDC_RISKS_AND_LIMITATIONS.md](./PDC_RISKS_AND_LIMITATIONS.md).
