# Improvement Roadmap

The ordering below prioritizes measurable value and low-risk validation. These are proposals; none changes the current application.

| Priority | Problem and proposed change | Files / concept | Measurement and trade-offs |
|---|---|---|---|
| 1 | No repeatable performance or concurrency harness exists. Add a standalone benchmark utility and fixed synthetic request fixtures. | New benchmark-only tooling; concurrency/load testing | Record p50/p95, throughput, errors, CPU, memory, and environment for repeated runs. Small implementation effort. Keep test prompts synthetic and Groq disabled by default. |
| 2 | Production worker settings are not documented or measured. Test a small Gunicorn worker/thread sweep on Linux or another production-like host using the existing WSGI entry point. | `wsgi.py`, deployment documentation; process/thread concurrency | Compare request rate, tail latency, errors, and worker memory. Multiple processes duplicate imported Python modules and the catalogue. Do not select worker count from a rule of thumb alone. |
| 3 | Cold import takes about 6.1 seconds in the recorded local environment, but the dominant cost is unknown. Profile import/startup before changing initialization. | `app_flask.py`, `utils/preprocessing.py`, `models/disease_predictor.py`; startup profiling/lazy loading | Measure cold-start median and memory before/after. The preprocessor and scenario helper are initialized but not used in the active response path; defer or remove them only after a behavior review. |
| 4 | Groq's synchronous call can hold a request worker during remote latency. Measure it with controlled prompts, then consider bounded I/O concurrency if it is a real bottleneck. | `services/groq_responder.py`, WSGI configuration; threads or async I/O | Measure provider latency, timeout/fallback rates, queue depth, and overall p95. Threads are a small deployment change; ASGI migration is larger. Bound outstanding calls and preserve the deterministic safety layer. |
| 5 | Runtime model artifacts and legacy matching code can mislead maintainers about the active architecture. Document and verify their provenance and usage before deciding whether to retain or remove them. | `models/disease_model.pkl`, `models/vectorizer.pkl`, `models/disease_predictor.py`, legacy helpers in `app_flask.py` | Confirm no users or external tooling depend on the files before cleanup. Removing unused runtime artifacts could simplify startup/repository interpretation, but this is not a throughput optimization unless measured. |
| 6 | Horizontal replicas would eventually need shared state only if server-side sessions, shared rate limits, or queued work are introduced. | Future session/cache/queue architecture | Introduce Redis or a task queue only after a concrete cross-process requirement is identified. Added infrastructure creates operational, security, and failure-handling costs. |

## Recommended next step

First add and commit a small benchmark harness separate from the production package. Use it to compare the current Flask development server with a production WSGI configuration on a repeatable host. Record performance and memory before deciding whether to change application code. This creates a credible PDC evaluation without adding infrastructure prematurely.

## Non-goals for the current stage

- Do not add a thread pool around symptom extraction or the catalogue lookup: they are short, dependency-ordered operations.
- Do not add multiprocessing inside each request before a CPU-bound workload is measured.
- Do not label the Groq API integration as distributed execution.
- Do not add Redis, Celery, or a database without a demonstrated shared-state or background-job requirement.
- Do not claim a clinical accuracy improvement from performance changes.
