# Performance Analysis

## Scope and environment

This is a current-tree local baseline, not a before-and-after optimization study. Measurements were collected on Windows 11 with Python 3.14.0, Flask 3.1.3, NLTK 3.10.3, and 8 reported logical processors. The catalogue contained 3,245 product records and occupied approximately 2.35 MiB as JSON.

Groq was explicitly disabled for local request measurements. No API key was configured in the benchmark process, so live Groq latency was not measured and no prompts were sent to the external service.

## Measurements

| Measurement | Method | Result |
|---|---|---:|
| Cold Python process plus `import app_flask` | Five independent subprocess runs | Median 6.10 s; observed range 5.91–7.19 s |
| Deterministic application-level symptom analysis | 300 calls to `app_flask.analyze_symptoms` for one fixed symptom message | Median 9.82 ms; p95 13.01 ms |
| Medicine retrieval | 1,000 calls to `medicine_retriever.retrieve(["fever", "cough"], limit=3)` | Median 8.71 ms; p95 12.44 ms |
| Threaded local HTTP test, 1 client | One client, 10 sequential messages, cookie maintained | 32.08 requests/s; median 26.38 ms; p95 34.87 ms; 0 errors |
| Threaded local HTTP test, 5 clients | Five independent sessions, 10 messages each | 41.34 requests/s; median 99.29 ms; p95 152.79 ms; 0 errors |
| Threaded local HTTP test, 10 clients | Ten independent sessions, 10 messages each | 35.28 requests/s; median 236.46 ms; p95 319.01 ms; 0 errors |
| Threaded local HTTP test, 20 clients | Twenty independent sessions, 10 messages each | 39.65 requests/s; median 405.97 ms; p95 591.52 ms; 0 errors |

Percentiles for request timings use the nearest-rank p95. Startup uses five samples, so only its median and range are reported; a startup p95 from five samples would be misleadingly imprecise.

## Method and limitations

The HTTP test used a temporary in-process Werkzeug server with `threaded=True`, bound to loopback. Each simulated client retained its own cookie and sent ten sequential messages. This verifies that this small synthetic workload completed under concurrent local requests; it is not a production WSGI deployment test, a sustained stress test, or a comparison between worker configurations.

The benchmark ran once per concurrency level. The modest throughput variation and increasing latency at 10 and 20 clients do not establish a scaling curve. No CPU sampling or trustworthy process-memory measurement was captured. Memory utilization is therefore **not measured**. Groq latency, timeout frequency, and live API error rate are also **not measured**.

The repository's earlier historical figures (cold startup about 12.1 s, post-import memory about 413.9 MiB, deterministic processing about 5.61 ms, and retrieval about 0.092 ms) were not produced by this run and cannot be compared directly without reproducing their measurement method, hardware, software versions, and exact code revision.

## Interpretation

- Import/startup is materially slower than a single deterministic analysis call. Eager initialization of NLTK, scenario parsing, and service/catalogue objects is a candidate for profiling; this report does not prove which import dominates.
- Catalogue lookup is local and indexed, but still costs several milliseconds in this environment. It is not currently a justification for adding threads or a distributed cache.
- In the local threaded test, per-request latency rises with client count while throughput plateaus around the measured range. This motivates testing production worker configurations; it does not demonstrate a need for distributed infrastructure.
- With Groq enabled, synchronous remote I/O is likely to dominate response time when the provider is slow, but its impact remains unquantified here.
- No sequential-versus-parallel paired run was performed. Speedup, parallel efficiency, and percentage latency reduction are consequently **not calculated**.

## Correctness check

`python test_chatbot.py` completed successfully: 48 tests passed in 4.578 seconds. The tests verify symptom interpretation, safety priority, catalogue behavior, session isolation, usage text, and mocked Groq behavior. Passing them demonstrates the existing behavior covered by those tests; it does not validate production scalability or clinical correctness.

## Next measurements

The next performance experiment should use a committed, repeatable load-test harness and a production-like WSGI server. Sweep worker/thread counts with identical workloads and collect p50/p95 latency, throughput, errors, CPU, and per-process memory. Separately measure Groq with controlled non-sensitive prompts and record provider latency, timeout behavior, and fallback rates.
