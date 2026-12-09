# Parallel and Distributed Computing

## Executive summary

The current chatbot contains no explicit application-level parallel or distributed task implementation. Its core path is deterministic and synchronous. Multiple HTTP requests can be served concurrently if the chosen WSGI server is configured to do so, but the repository does not configure or benchmark a production worker pool.

The optional Groq service is a remote API dependency. Calling an external API does not, by itself, make this application a distributed-computing system.

## Current implementation status

| Concept | Status in this repository | Evidence and implications |
|---|---|---|
| Threads within a request | Not implemented | No `threading`, executor, or worker-pool use in Python application code. |
| Concurrent HTTP requests | Server-dependent | `wsgi.py` exposes the Flask application; `requirements.txt` includes Gunicorn, but no worker/thread configuration or deployment file is supplied. |
| Multiprocessing | Not configured | No process pool or application process orchestration. A production WSGI server could use multiple worker processes when deployed. |
| Python async I/O | Not implemented | Groq uses blocking `urllib.request.urlopen`; Flask routes are synchronous. Browser `fetch` being `async` is client-side asynchronous I/O, not an async Python server. |
| Distributed task execution | Not implemented | No queue, broker, distributed cache, database, or task scheduler. |
| In-memory indexing | Implemented | `MedicineRetriever` builds a product symptom-token index once when the app is initialized. This is a local lookup optimization, not distributed processing. |
| External service call | Optional | Groq is an external API. The request thread waits synchronously for its response, with a configured timeout. |

## Request execution and concurrency

Within one symptom request, the main steps depend on each other:

1. Interpret the user's message and prior context.
2. Apply deterministic emergency and evidence checks.
3. Retrieve product matches from confirmed symptoms.
4. Build follow-up questions and a local reply.
5. Optionally wait for Groq to generate the conversational wording.
6. Attach the application-controlled safety text and cards.

There is no useful parallel split between the initial symptom extraction and catalogue retrieval because retrieval needs the extracted confirmed symptoms. The catalogue is only a few megabytes and indexed in memory; a thread pool would add coordination overhead without reducing its dependency chain. Similarly, the local analysis and retrieval timings in [Performance Analysis](./PERFORMANCE_ANALYSIS.md) are short compared with potentially variable remote-LLM latency.

The natural first concurrency boundary is across independent HTTP requests. A WSGI server can run requests in threads, processes, or both. That is deployment-level concurrency rather than parallel execution of a single user's analysis. The current session data is carried in Flask's signed cookie, so workers do not need a shared session database for this feature. All workers must use the same strong `FLASK_SECRET_KEY`.

## Threads versus processes

### Threads

Threads are useful when request workers spend time waiting on network I/O, including the synchronous Groq call. They can overlap waiting time for different users. They do not make Python CPU-bound work execute in parallel under the standard CPython GIL, and they share process memory.

The app's module-level catalogue and indexes are initialized at startup. Request code mostly reads these structures and updates per-request Flask session state. Any future mutable global counters, reloadable catalogues, or in-memory conversation storage would need explicit synchronization or a different storage design.

### Processes

Multiple WSGI worker processes can use multiple CPU cores for separate requests and avoid the GIL between processes. They also replicate the Python runtime, NLTK imports, catalogue, and indexes, increasing memory use. Worker count should be selected from measured memory and target concurrency, not guessed.

The repository includes Gunicorn as a dependency for Unix-like production deployments and provides `wsgi:application` as an entry point. A command such as `gunicorn --workers 2 wsgi:application` is a possible deployment configuration, not a configuration implemented or validated by this repository. Gunicorn is not the Windows development server.

## Asynchronous I/O

`services/groq_responder.py` performs one blocking HTTP request. The caller waits until Groq responds or times out. If LLM latency becomes a measured bottleneck, compare:

1. A bounded threaded WSGI deployment, which is the smallest change for I/O concurrency.
2. A deliberately chosen ASGI-compatible architecture with an asynchronous HTTP client, if request scale justifies the migration.

Converting a Flask view to `async def` alone is not evidence of improved throughput. Any design must bound outstanding LLM calls, preserve timeouts and fallback behavior, and ensure the deterministic safety layer remains authoritative.

## Distributed computing

No current workload requires distributed execution. The product catalogue is loaded locally, there are no long-running jobs, and the browser-cookie session does not require shared server-side state. Adding Redis, Celery, or a distributed database without measured need would add deployment and failure modes without addressing a demonstrated bottleneck.

Consider shared infrastructure only if deployment requires horizontal replicas with server-side sessions, rate limits, shared cache invalidation, or independent long-running jobs. Each such need should be measured and specified first.

## Measurement plan

The current numbers are a local baseline, not evidence of parallel speedup. A defensible PDC evaluation should:

1. Run identical deterministic workloads against one worker and several worker/thread configurations.
2. Use the same hardware, Python build, catalogue, request mix, session behavior, warm-up, and test duration.
3. Record throughput, median and p95 latency, error rate, CPU, and per-worker/private memory.
4. Keep Groq disabled for local processing comparisons, then separately measure it using controlled synthetic prompts and an explicitly configured key.
5. Report speedup as `T_serial / T_parallel` only for comparable work, and parallel efficiency as `speedup / worker_count`.

Because no equivalent production worker-count sweep or instrumented memory baseline exists yet, this project currently has no verified parallel speedup or parallel efficiency. See [Benchmarking](./BENCHMARKING.md) for what can be repeated today.
