# PDC Risks and Limitations

## Safety and correctness risks

| Risk | Current status | Handling in a proposed implementation |
|---|---|---|
| Emergency response waits on Groq | The symptom path constructs a deterministic emergency instruction but can still call the synchronous Groq responder afterward. A timeout may delay the completed response. | Add a deterministic emergency bypass before any external call. Test confirmed and suspected emergency cases with a patched responder and assert it is never called. Keep emergency checks ahead of catalogue retrieval. |
| Emergency signal lost through reordered turns | Conversation analysis merges prior status with later corrections; later negation can intentionally update a symptom. Concurrently processing turns could apply a correction in the wrong order. | Keep one browser conversation's turns ordered. Do not parallelize turn mutations; explicitly test corrections, negation, and carried-forward state. |
| Medical behavior changes during optimization | Retrieval depends on confirmed symptoms/evidence and excludes emergency cases; recorded usage is a catalogue string and not an individualized dose. | Retain existing tests for emergency exclusion, negation, overdose, antibiotic exclusion, exact usage text, and Groq output validation. Compare functional outputs before and after performance changes. |
| Groq invents or changes unsafe information | Groq output is optional and is validated; recorded medicine usage uses a separate exact-catalogue path. | Do not move emergency, dosage, or suitability decisions into parallel/remote work. Preserve deterministic output and use mocks for failure-path tests. |

## Concurrency and state risks

| Risk | Current status | Mitigation |
|---|---|---|
| Same-session concurrent updates | Flask default session is cookie-backed. Two simultaneous requests can read the same prior cookie and return competing updated histories; the last response stored by the browser may lose a turn. | Keep the UI to one in-flight message per browser. If simultaneous same-user turns become a requirement, add explicit sequencing/version conflict handling; do not assume sticky routing fixes it. |
| Shared mutable globals | Catalogue/index data is initialized globally and read during requests. Some legacy helpers use lazy global caches. | Keep shared process data immutable after startup. Initialize caches before serving or use synchronization for any retained lazy initialization. Audit all mutable globals before enabling threads. |
| Per-process state divergence | Multiple processes have separate heaps and independent caches. | Treat data as versioned/read-only and restart workers on data changes. Avoid mutable per-user state in process globals. |
| Process memory multiplication | Each worker initializes Python objects and caches. Fork copy-on-write sharing is platform/runtime dependent; Windows process behavior differs. | Measure resident memory per worker and total memory; benchmark worker counts. Remove/defer unused scenario and NLP initialization before scaling. |
| Nested concurrency and resource exhaustion | Server threads multiplied by per-request pools could create unbounded work. | Do not add a nested pool by default. Bound worker/thread counts, request size, and external-call concurrency; test overload and graceful failure. |
| Deadlocks or leaked tasks | No task executor exists today. A future executor may block joins or leave work running after caller timeouts. | Prefer server-managed bounded request concurrency. If a pool is later justified, use explicit lifecycle, bounded queues/timeouts, no nested waits, and tests for cancellation/shutdown. |

## External API and network risks

| Risk | Current status | Mitigation |
|---|---|---|
| Provider latency and failure | Groq uses blocking `urlopen`, with a configurable timeout clamped between 3 and 30 seconds; request failures fall back to local wording. | Measure external duration separately. Keep the emergency bypass, retain timeouts, cap concurrent calls, and test timeout/HTTP failure. |
| Rate limits across workers | A process-local concurrency limit would be multiplied by each worker and host. | Size total calls deliberately. If multiple hosts require a strict global cap, introduce a shared limiter only with that concrete requirement; Redis is a possible later mechanism, not a present dependency. |
| Connection reuse and lifecycle | The current implementation opens a blocking urllib request per call; no shared pool/client lifecycle is present. | If transport changes, use a bounded connection pool/client with connect/read timeouts, correct close/shutdown, and thread-safety documented for the chosen library. Do not switch clients solely for terminology. |
| Cancellation | A client disconnect or thread timeout does not necessarily stop a blocking network call already in progress. | Preserve explicit upstream timeout and account for work that continues until timeout. Do not promise that cancelling a Python future cancels the HTTP operation. |
| Health-data disclosure | When enabled, recent conversation text and structured medical context are sent to the configured external provider. | Keep the feature opt-in/configurable, minimize payload, disclose the external processing, never log payloads, and use mocked responses for routine load tests. |

## Startup, caches, and operations

| Risk | Current status | Mitigation |
|---|---|---|
| Large scenario initialization | Startup reads a roughly 32.3 MB file with 50,000 scenario headers and stores parsed samples, although the active route does not call the scenario retrieval wrapper. | Confirm all call sites, then remove or lazily load only if behavior is preserved. Measure cold start and worker memory. Do not delete the data file as part of a PDC change. |
| NLTK startup network access | A global preprocessor initialization checks and may best-effort download NLTK datasets; its methods are not called in the active route. | Remove/defer only after a call-site and compatibility audit. For controlled deployments, provision resources at build/deploy time or set `DISABLE_NLTK_DOWNLOADS=1`; avoid simultaneous downloads from workers. |
| Cache invalidation | Catalogue and token index are process-local and built from JSON at startup. | Treat data as immutable for a worker lifetime; version and restart on update. Do not add cache invalidation complexity without mutable data or measured pressure. |
| Overload and worker starvation | Every active Groq call occupies a synchronous worker until completion or timeout. | Use measured bounded worker/thread counts and concurrency limits. Expose upstream timeout/failure metrics and return safe local fallback; avoid unbounded in-memory task queues. |
| Weak deployment configuration | The app has a development fallback secret key if `FLASK_SECRET_KEY` is absent. | Deployment must set a strong shared secret through secure configuration and use HTTPS. Do not store secrets in the repository. This is required for safe multi-host cookie-session behavior. |
| Windows versus production server | Gunicorn is declared but is generally used on Linux/macOS; the repository's current environment is Windows. | Perform the multi-process Gunicorn benchmark on a supported Linux/macOS host or equivalent deployment environment. Do not present Flask development-server results as Gunicorn results. |

## Distributed-system trade-offs

The current app has no broker, distributed cache, database, or inter-process communication protocol. Groq is a remote service dependency, but that alone does not make the application's own computation a distributed task system. Running multiple WSGI processes on one host is multiprocessing, not multi-host distributed computing.

If actual multi-host distribution becomes a requirement, plan for network failures, shared configuration, consistent catalogue versions, global provider limits, health checks, deployment and rollback. Cookie-backed sessions avoid a session database for current state, but all app replicas must share a secure Flask secret. Redis is justified only by a chosen server-side state/global limiter/shared cache. Celery is justified only by future durable background jobs; using it for the present synchronous response path would add a broker and failure states without a demonstrated benefit.

## Limitations of the proposed performance strategy

- A controlled mock isolates server behavior but cannot predict real provider latency, throttling, or availability.
- A benchmark on one machine does not establish production scale-out behavior.
- More throughput may not mean lower latency for one user.
- More processes can improve parallel execution while exhausting memory due to duplicated runtime data.
- Python threads improve I/O overlap more readily than CPU-bound Python throughput.
- Speedup and parallel-efficiency ratios are meaningful only when the compared workload and processor count are clearly defined.
- No benchmark numbers or guaranteed improvements are included in this plan. See [PDC_BENCHMARKING_PLAN.md](./PDC_BENCHMARKING_PLAN.md) for controlled measurement criteria.
