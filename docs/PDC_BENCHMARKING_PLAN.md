# PDC Benchmarking Plan

## Purpose and status

This plan defines how to measure the current baseline and later proposals. It contains no benchmark results. Do not report projected benefits as measurements, and do not compare a local-only baseline with a network-enabled candidate as if the change were due to PDC.

## Benchmark variants

| Variant | Description | Groq configuration |
|---|---|---|
| A — Serial local baseline | Current Flask request path with normal local processing | Disabled |
| B — Controlled I/O baseline | Same application and request corpus | Mocked Groq response with a fixed, recorded delay and response body |
| C — Multi-process | Same code and data under WSGI with 1, 2, then 4 worker processes | Run disabled and mocked modes |
| D — Bounded threads | Compare WSGI synchronous workers with `gthread`, holding total configured capacity and test conditions explicit | Run disabled and mocked modes |
| E — Optional async/fan-out | Only if a prior result identifies a remaining bottleneck | Same local and controlled-mock conditions |
| F — Live provider observation | Separate, limited and rate-compliant external API run | Real Groq; report external latency and failures separately |

The fixed mock delay is a test control, not a claim about Groq's real latency. Never use live API calls as the primary high-concurrency stress test.

## Controlled conditions

Record for every run:

- Git revision and any uncommitted changes, Python and package versions, operating system, CPU/core count, memory, server command, worker/thread settings, and relevant environment flags.
- Whether Flask debug/reloader is disabled; use the same production-style server for all deployment variants.
- Catalogue/scenario data version, warm-up method, request corpus, message ordering, and whether each virtual user has an isolated cookie/session.
- Groq mode, mock delay and response, configured timeout, and whether the app's emergency bypass is active.
- Number of client users, total requests, test duration, run timestamps, and raw result files.

Use the same machine and code revision for comparisons, warm the application consistently, and run variants in randomized or alternating order where practical to reduce thermal/background-load bias. Repeat each point at least three times and report each run plus the median across runs. Keep system load stable and note deviations.

## Scenarios and concurrency

Test a controlled set of representative inputs:

1. Greeting/local short path.
2. Non-emergency symptom turn with sufficient and insufficient evidence.
3. Follow-up turn that merges prior symptom context.
4. Medicine catalogue question.
5. Confirmed and suspected emergency turns.
6. Groq-disabled, fixed-delay mock, timeout/failure mock, and separately controlled live-provider cases.

For load levels, test 1, 5, 10, and 20 simultaneous users. Test 50 only if hardware and API policy permit. Each virtual user should maintain its own cookie jar and use a fixed, recorded sequence of turns; do not let requests from one user race unless same-session concurrency is the deliberate test. Include a warm-up phase excluded from reported results and enough measured requests to produce a meaningful p95; document exact counts rather than assuming a short run is statistically stable.

Run local-only and mocked-I/O cases separately. For the mock, use a local deterministic response with an explicitly configured fixed wait. Avoid a hidden live provider call in a supposedly local test.

## Metrics

| Metric | Measurement |
|---|---|
| Application processing time | Time inside request handling excluding the external Groq interval; measure with monotonic clock boundaries. |
| External API wait | Time from request dispatch to completed/failed Groq response, including network/provider wait. Track timeout count separately. |
| End-to-end response time | Client-observed duration from sending the request until receiving the complete HTTP response. This includes queueing and server/network overhead. |
| Average, median, p95 | Compute from individual request durations; retain per-request results to make the calculations auditable. |
| Requests per second | Successful completed requests divided by measured interval. Report attempted and successful counts. |
| CPU utilization | Capture host and per-worker process CPU during the measured interval using OS process counters. |
| Memory utilization | Record resident memory per worker and total application memory after warm-up and under load. |
| Error rate | HTTP errors, client failures, timeouts, malformed responses, and unexpected application failures divided by attempted requests; show categories separately. |
| Speedup | `S = baseline elapsed time / candidate elapsed time` for the same defined workload and concurrency. State whether the denominator is latency or total workload time. |
| Parallel efficiency | `E = S / P`, where `P` is the number of comparable workers/processing units. Report limitations for I/O-bound workloads and non-linear scaling. |
| Startup cost | Cold-start duration, first-request duration, and post-warm-up memory; report separately from steady-state throughput. |

Do not treat one request's external API latency as CPU processing. Do not average concurrent requests only by wall-clock run time; retain individual client timings and errors.

## Timing boundaries

Add opt-in monotonic timing around:

1. Route entry/validation.
2. Session/context and deterministic symptom/emergency analysis.
3. Catalogue and follow-up work.
4. Groq request start/end.
5. Response serialization and route completion.
6. Client send-to-response duration in the load client.

Store aggregate metrics or non-identifying request IDs only. Never log symptom text, conversation history, API keys, or full request/response payloads. Validate timing code does not change outputs.

## Fair comparison procedure

1. Freeze a revision and record environment/data. Run the full functional and medical-safety suite before timing.
2. Use the same input sequence, session state, response behavior, payload sizes, and network location for each variant.
3. First compare local-only mode. This isolates process/thread overhead and local CPU from provider variation.
4. Next compare controlled mock mode with the same fixed wait. This measures the ability to serve other requests while one request waits on I/O; it does not predict actual provider performance.
5. Only after these runs, perform a small live-provider observation within the provider's rate limits. Report API and network variation separately; do not use it as an unrestricted load test.
6. Repeat each point, retain raw timings, calculate metrics consistently, and report errors and memory alongside any speedup.
7. Verify response equivalence, session isolation, and safety output for every candidate. A faster implementation that changes safety or response behavior is not a valid improvement.

## Interpreting outcomes

- If local-only work dominates and CPU is saturated, process workers may improve throughput; check memory and p95.
- If mocked-Groq waits dominate and workers are occupied, bounded threads may improve concurrent capacity. They do not make a single external request faster.
- If response time is dominated by actual Groq latency, more workers/threads may increase concurrent capacity but cannot reduce that API's individual latency.
- If CPU stays low and requests wait on provider limits, adding workers can increase failures rather than useful throughput.
- If startup is slow or memory high before traffic, address the unused eager loading noted in [PDC_ANALYSIS.md](./PDC_ANALYSIS.md) before scaling worker count.
- If changes do not produce repeatable improvement, retain the simpler design and report that outcome honestly.
