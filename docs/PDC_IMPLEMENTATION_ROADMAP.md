# PDC Implementation Roadmap

## Scope and status

This is an incremental proposal. No stage below has been implemented by this audit. Preserve the current app behavior and existing medical safety tests at every stage. Do not add a queue, Redis, or an async framework as part of the initial PDC work.

## Stage 0 — Establish a trustworthy baseline

1. **Objective:** Capture current behavior and performance before changing execution.
2. **PDC concept:** Experimental method and serial baseline.
3. **Likely files:** `app_flask.py` for opt-in timing boundaries; `test_chatbot.py` for instrumentation behavior; a new standard-library benchmark client under `benchmarks/`.
4. **Dependencies:** No new runtime dependency. Use `time.perf_counter`/`time.monotonic`, standard-library HTTP and concurrency clients, and OS process monitoring.
5. **Expected behavior:** Record request total, local work, and Groq duration separately; log no raw symptom text or secrets. Keep timing disabled or low-overhead by default.
6. **Risks:** Instrumentation can perturb timings or leak health data through logs. Use aggregate timings and request IDs only.
7. **Tests:** Ensure logging is bounded, does not alter response payloads, and handles Groq-disabled and mocked-Groq paths.
8. **Benchmark:** Run baseline at 1, 5, 10, 20, and 50 concurrent users where hardware permits; use local-only and fixed-delay mocked-Groq scenarios.
9. **Expected measurable benefit:** None claimed; this stage provides the comparison reference.
10. **Completion:** Reproducible command, environment record, response correctness, timings, and an unmodified baseline revision are documented; no fabricated results.

## Stage 1 — Make emergency response independent of Groq

1. **Objective:** Prevent optional network latency from delaying a deterministic emergency response.
2. **PDC concept:** Safety-first orchestration and latency isolation.
3. **Likely files:** `app_flask.py`; focused cases in `test_chatbot.py`.
4. **Dependencies:** None.
5. **Expected behavior:** On confirmed or suspected emergency signals, skip Groq and return deterministic emergency text. Existing overdose and medicine-follow-up paths remain local and retain priority.
6. **Risks:** A guard placed at the wrong level may miss a current or carried-forward signal, or may change non-emergency wording.
7. **Tests:** Patch the Groq callable and assert it is not invoked for confirmed/suspected emergency turns; verify emergency text remains present and no product cards are returned. Retain all existing negation/correction and medicine-safety tests.
8. **Benchmark:** With a deliberately slow fixed-delay mock, confirm emergency response time does not include that mock delay. Do not call the live API to test this property.
9. **Expected measurable benefit:** Removes the optional Groq wait from emergency-turn response time; quantify against the controlled mock and report no live-service claims from mocks.
10. **Completion:** Safety tests pass, no emergency path invokes Groq or catalogue recommendations, and ordinary non-emergency Groq behavior is unchanged.

## Stage 2 — Reduce startup work that is not used by active routes

1. **Objective:** Reduce cold-start and per-worker memory overhead while retaining intended behavior.
2. **PDC concept:** Resource lifecycle and per-process initialization efficiency.
3. **Likely files:** `app_flask.py`, possibly `models/disease_predictor.py` and `utils/preprocessing.py`; tests in `test_chatbot.py`.
4. **Dependencies:** None. Do not remove data or model artifacts as part of this stage.
5. **Expected behavior:** Avoid eagerly loading the 32.3 MB/50,000-header scenarios file or initializing/downloading NLTK resources if those features are not required by the active application. If a retained style-follow-up path is expected to be used, initialize it lazily and explicitly.
6. **Risks:** A seemingly unused helper may be a compatibility surface or future feature. Import-time behavior and tests may rely on current objects. NLTK downloads may race if left at worker startup.
7. **Tests:** Search all call sites; test active route outputs before/after; directly test any scenario helper that remains supported; run with network unavailable and `DISABLE_NLTK_DOWNLOADS=1`.
8. **Benchmark:** Compare cold startup time, first-request time, and resident memory at one and multiple worker counts. Keep catalogue behavior and response tests equivalent.
9. **Expected measurable benefit:** Lower startup latency and memory per worker if the unused initialization is confirmed as a material cost. No numerical target is claimed until measured.
10. **Completion:** All call sites have been audited, relevant behavior has tests, startup and memory comparisons are recorded, and no functionality is silently discarded.

## Stage 3 — Multi-process WSGI deployment

1. **Objective:** Serve independent users in parallel and isolate request failures.
2. **PDC concept:** Multiprocessing and CPU parallelism across requests.
3. **Likely files:** `wsgi.py` only if entry-point adjustments are needed; a new Gunicorn configuration or deployment instructions; benchmark scripts and tests. Do not change the message-processing pipeline unnecessarily.
4. **Dependencies:** Gunicorn is already listed in `requirements.txt`; run the production comparison on a supported Linux/macOS environment. The current Windows development environment is not a substitute for a Gunicorn deployment test.
5. **Expected behavior:** Gunicorn imports `wsgi:application`; configurable worker counts handle separate requests. Conversation state remains cookie-based.
6. **Risks:** Per-process memory multiplication, repeated startup work, worker saturation on Groq, deployment incompatibility, and loss of same-browser simultaneous updates.
7. **Tests:** Smoke-test startup and `/`/`/chat` via the WSGI server; run the full existing `unittest` suite; verify session isolation and emergency behavior across workers.
8. **Benchmark:** Compare 1, 2, and 4 workers on identical hardware and request mixes; test local-only and fixed-delay-Groq mock modes.
9. **Expected measurable benefit:** Higher concurrent throughput and lower queueing under load if the baseline is worker-limited. Single-request local compute latency may not improve.
10. **Completion:** All worker settings, memory, error rate, response correctness, and measured throughput/p95 are recorded; a worker count is selected from evidence rather than a rule of thumb.

## Stage 4 — Bounded threaded request handling

1. **Objective:** Determine whether other requests can progress more efficiently while one worker waits on blocking Groq I/O.
2. **PDC concept:** Multithreading for I/O concurrency.
3. **Likely files:** Gunicorn configuration/deployment instructions and benchmark scripts; `app_flask.py` only if required for a safe, explicit Groq concurrency limit.
4. **Dependencies:** Gunicorn's `gthread` worker is already part of the listed server dependency; Python threading support is standard library.
5. **Expected behavior:** Compare a bounded number of threads per worker with synchronous workers. Keep all mutable request/session data local; share only immutable process data.
6. **Risks:** API rate-limit pressure, thread exhaustion, memory growth, races in any future mutable globals, and multiplying concurrency across processes.
7. **Tests:** Repeated concurrent request tests with separate clients/cookies; ensure identical safety and catalogue output; simulate timeouts and upstream failures.
8. **Benchmark:** Compare worker/thread combinations under the same request and mock-latency distribution. Include Groq-disabled mode so local compute is not conflated with waiting.
9. **Expected measurable benefit:** Better request throughput and/or p95 under I/O waits; no claimed CPU speedup.
10. **Completion:** Keep threading only if repeated trials improve the target metric without unacceptable errors, memory, or upstream-limit impact.

## Stage 5 — Optional in-request fan-out or async transport

1. **Objective:** Test whether a measured local bottleneck or worker-occupancy problem remains after Stages 0–4.
2. **PDC concept:** Bounded threads for independent local operations, or asynchronous I/O.
3. **Likely files:** `app_flask.py`, the affected service module, focused tests, benchmark scripts, and only if needed an ASGI/async deployment entry point.
4. **Dependencies:** Start with standard-library `ThreadPoolExecutor` for a controlled experiment. Add an async HTTP package only after a dependency decision is justified by measurements.
5. **Expected behavior:** If local fan-out is tried, launch only independent post-analysis work and join with bounded waits. If async I/O is tried, replace the blocking network path end-to-end without changing safety decisions.
6. **Risks:** Executor overhead, cancellation not stopping already-running work, deadlocks from nested pools, output-order changes, and async/WSGI lifecycle mismatch.
7. **Tests:** Deterministic concurrency tests, timeout and error handling, task cleanup, emergency bypass, exact functional equivalence, and no indefinite waits.
8. **Benchmark:** Compare against the best Stage 3/4 configuration on realistic local and mocked-I/O workloads.
9. **Expected measurable benefit:** None assumed. Revert/omit if the benefit is not material and reproducible.
10. **Completion:** A written measured case exists for the chosen approach; safety and behavior match; otherwise document why this stage was skipped.

## Stage 6 — Optional multi-host distributed deployment

1. **Objective:** Demonstrate actual scale-out only if the course requires distributed nodes or a real workload needs multiple hosts.
2. **PDC concept:** Distributed application replicas, network load balancing, and explicit shared-resource design.
3. **Likely files:** Deployment manifests/configuration, health checks, shared-secret configuration, and integration/load tests. Keep business logic changes minimal.
4. **Dependencies:** Hosting/load-balancer infrastructure. Redis is not required unless server-side session state, cross-host rate limits, or measured shared caching is introduced. Celery is not required without durable background jobs.
5. **Expected behavior:** Two or more application hosts serve cookie-backed sessions and equivalent versioned catalogue data; external API access remains bounded.
6. **Risks:** Network partition, configuration drift, inconsistent catalogue versions, secret mismatch, global provider rate limits, and more complex operations.
7. **Tests:** Cross-host session continuity, rolling deployment/catalogue consistency, host failure, rate limits, and medical safety behavior.
8. **Benchmark:** Compare one host and multiple hosts using the same distributed load generator and report network/load-balancer overhead.
9. **Expected measurable benefit:** Scale-out capacity or fault isolation only if observed; no benefit is presumed for the current small app.
10. **Completion:** Multiple hosts are genuinely exercised, shared dependencies are justified, failure behavior is documented, and results are reproducible.

## Recommended first implementation stage

Begin with **Stage 0**, because it establishes a fair baseline and shows whether Groq wait, startup work, or worker saturation is the bottleneck. Implement **Stage 1** before exposing emergency turns to more concurrency or load. Then reduce unused startup work and perform the single-host process comparison before considering threads, async, or distributed services.
