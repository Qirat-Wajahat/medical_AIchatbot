# Benchmarking

## Existing validation commands

Activate the project's virtual environment, then run the test suite:

```powershell
.\.venv\Scripts\Activate.ps1
$env:GROQ_LLM_ENABLED = '0'
python test_chatbot.py
```

This runs the existing 48 `unittest` cases. They are correctness tests, not a load benchmark.

Measure cold process plus application import time with five fresh processes:

```powershell
1..5 | ForEach-Object {
    (Measure-Command { python -c "import app_flask" }).TotalMilliseconds
}
```

This includes Python process startup and module initialization. Run it from the repository root with the intended virtual environment active and Groq disabled. Report each sample, median, Python version, and machine details.

## Local microbenchmarks

There is no committed benchmark runner in the current repository. The following PowerShell here-string is a reproducible one-off for the two local functions used in the performance report. It does not call Groq:

```powershell
$env:GROQ_LLM_ENABLED = '0'
@'
import math
import statistics
import time
from app_flask import analyze_symptoms, medicine_retriever

def measure(call, count):
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000)
    ordered = sorted(samples)
    p95 = ordered[math.ceil(0.95 * len(ordered)) - 1]
    return statistics.median(samples), p95

message = "I have fever and cough since yesterday."
analysis = measure(
    lambda: analyze_symptoms(message, conversation_messages=[message]),
    300,
)
retrieval = measure(
    lambda: medicine_retriever.retrieve(["fever", "cough"], limit=3),
    1000,
)
print("analysis median_ms=%.3f p95_ms=%.3f" % analysis)
print("retrieval median_ms=%.3f p95_ms=%.3f" % retrieval)
'@ | python -
```

These are in-process timings after imports and catalogue initialization. They do not include browser rendering, network transport, Groq, or process startup.

## Concurrent-user experiment

The reported concurrency figures came from an ephemeral local harness using Werkzeug's in-process threaded server, independent cookie jars per simulated client, and ten sequential messages per client. No benchmark script was retained in the repository. Treat those figures as an exploratory baseline only; the exact harness should be committed before using subsequent results as a reproducible academic comparison.

For a valid worker-scaling experiment:

1. Use a production-like WSGI server and keep the request mix, message sequence, session behavior, duration, and host fixed.
2. Compare one worker with a small, documented sweep of worker/thread counts.
3. Warm each configuration consistently, then run multiple trials long enough to reach steady load.
4. Record request count, successful and failed responses, throughput, median and p95 latency, CPU, and per-process memory.
5. Run deterministic tests with Groq disabled. Measure Groq separately using synthetic prompts only, with the key supplied outside source control.
6. Check correctness and safety tests after any optimization.

Do not treat an HTTP request concurrency test as a benchmark of CPU parallel speedup unless the compared runs execute the same work under controlled configurations.

## Reporting

For a baseline and candidate implementation, report the environment, code revision, exact command or harness, warm-up, sample count, and raw trial results. Calculate:

- `speedup = baseline elapsed time / candidate elapsed time` for equivalent work.
- `throughput change = (candidate requests/s / baseline requests/s - 1) × 100%`.
- `latency reduction = (baseline latency - candidate latency) / baseline latency × 100%`.
- `parallel efficiency = speedup / worker count`, only when the speedup experiment is a comparable parallel-work test.

Include resource overhead and error rates. Do not infer success from a lower mean alone; report median and p95 and check that chatbot behavior remains correct.
