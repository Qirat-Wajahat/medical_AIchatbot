# Proposed PDC Architecture

## Status

This document describes a proposed target; it does not describe implemented PDC behavior. The current app remains the synchronous Flask baseline documented in [PDC_ANALYSIS.md](./PDC_ANALYSIS.md). No source files or dependencies were changed for this plan.

## Design principles

1. Keep the existing Flask application and message semantics unless measurements demonstrate a limitation.
2. Run deterministic emergency and overdose checks before optional, nonessential work.
3. Treat each conversation turn as ordered stateful work. Do not reorder or concurrently mutate the same session.
4. Demonstrate parallelism primarily by serving independent requests in multiple worker processes.
5. Use bounded threads as an I/O-concurrency experiment for blocking Groq calls, not as an assumed CPU speedup.
6. Keep static catalogue/index data read-only. Add shared infrastructure only for a measured requirement.
7. Distinguish process-level parallelism on one host from distributed computing across networked hosts.

## Proposed single-host request architecture

```mermaid
flowchart TD
    U[Browser / concurrent users] --> LB[Optional reverse proxy or local load balancer]
    LB --> WSGI[Production WSGI server]
    WSGI --> W1[Flask worker process 1]
    WSGI --> W2[Flask worker process 2]
    WSGI --> WN[Flask worker process N]

    subgraph Worker["Each worker has its own Python process"]
        R[Validate request and load signed-cookie session]
        S[Ordered local symptom/context analysis]
        E{Emergency or overdose?}
        SAFE[Return deterministic safety response]
        G{Evidence sufficient and no emergency?}
        M[Read-only local medicine index lookup]
        SKIP[Skip catalogue lookup]
        F[Select follow-up questions]
        JOIN[Integrate facts and deterministic fallback]
        L{Groq enabled and safe to call?}
        API[Bounded synchronous Groq request]
        OUT[Validate optional wording, preserve safety output, update session]

        R --> S --> E
        E -->|Yes| SAFE --> OUT
        E -->|No| G
        E -->|No| F
        G -->|Yes| M --> JOIN
        G -->|No| SKIP --> JOIN
        F --> JOIN
        M -. Independent work; parallelize only if measured .-> F
        JOIN --> L
        L -->|No| OUT
        L -->|Yes| API --> OUT
    end

    W1 --> R
    W2 --> R
    WN --> R
    OUT --> U

    DATA[Immutable medicines.json and prebuilt index] -. loaded once per worker .-> M
```

The dotted medicine/follow-up fan-out is a possible experiment only. Both tasks depend on the completed structured analysis, and their outputs are needed before response integration. Since each is small local work, the default proposal is to keep them simple and sequential until a benchmark shows a repeatable gain. The primary parallel activity is different users' requests executing simultaneously in separate processes.

### Safety ordering

For symptom messages, run deterministic analysis first. A confirmed or suspected emergency must take a local response path and must not wait for Groq or catalogue matching. For medicine questions, keep the current local overdose/emergency checks ahead of any external response. The existing symptom path can call Groq after detecting an emergency; add an explicit bypass before increasing concurrency. Parallel execution must not make an emergency response dependent on an executor queue, worker availability for a nonessential task, or remote API health.

## What runs concurrently and what remains sequential?

| Work | Proposed execution | Why |
|---|---|---|
| Separate user requests | Concurrent across WSGI workers; optionally threads within a worker | This is the meaningful workload-level concurrency opportunity. |
| CPU-heavy work from separate requests | In parallel across worker processes on multiple cores | Processes bypass the GIL for Python CPU execution, with additional memory cost. |
| One conversation turn | Sequential state transition | The current turn must merge with prior context and later corrections; its history cannot be arbitrarily reordered. |
| Emergency/overdose analysis | Deterministic and first | Safety decision is authoritative and must not depend on remote services. |
| Catalogue retrieval | After analysis and safety/evidence gate | It depends on confirmed symptoms and must be omitted for emergency cases. |
| Follow-up selection | After structured state is known | It skips already known and previously asked topics. |
| Groq wording | After validated structured context; optional | One blocking remote request. Do not use it to create emergency decisions, medicine usage, or dosing. |

The threading implementation to test first is the WSGI server's bounded thread worker, not a nested `ThreadPoolExecutor` created per chat request. Avoid multiplying server threads by an additional per-request executor pool.

## Process deployment

**Proposed.** Use the existing WSGI callable `wsgi:application` under Gunicorn on a supported Linux/macOS deployment. Begin with one worker as a control, then compare small worker counts (for example 2 and 4) and bounded `gthread` configurations on the same host. Select settings from measured latency, throughput, memory, and error rate; do not use a fixed workers-per-core formula as a substitute for testing. Run without Flask's development server and debug mode for production comparisons.

Each process has its own Python heap and its own catalogue/index, scenario model, and any in-process cache. Operating systems may share some pages after a fork until copy-on-write, but this is not guaranteed and must not be used as a memory budget. The current global data is read-only during normal request handling. If future code mutates it, synchronization or immutable replacements will be needed. Startup optimization should be addressed before increasing worker count because the current import path parses a large, unused scenario file in each worker.

Flask's default signed-cookie session lets independent workers read the same browser-carried state without sticky routing or a server session store. Concurrent requests from the same browser can nevertheless race: both may read the same old cookie and return different updates, with the last response overwriting the earlier state. Preserve one in-flight message per browser in the UI or add explicit versioning/serialization if concurrent turns become a requirement.

## Threading and asynchronous I/O

**Proposed — bounded WSGI threads.** Groq uses blocking `urlopen`, so a WSGI thread worker can allow another request to progress while one thread waits on network I/O. Bound threads and worker count, preserve the current timeout, and measure rate-limit and memory effects. A single-process threaded server is not equivalent to CPU parallelism in CPython.

**Optional, not a first-stage rewrite — async HTTP.** If process/thread measurements show excessive worker occupation at the expected load, an async HTTP client may improve I/O multiplexing. That requires an end-to-end async-compatible serving model and correct lifecycle/timeout/cancellation handling. Flask's async-view support alone does not turn a WSGI deployment into an asynchronous server. Keep Flask unless the benchmark establishes a need for a larger architectural change.

## Distributed architecture: optional only

Calling Groq is a remote API integration, but it does not make the application's own task processing a distributed system. Multiple Gunicorn workers on one machine provide multi-process parallelism, not multi-host distribution.

```mermaid
flowchart LR
    USERS[Users] --> EDGE[Load balancer]
    EDGE --> A[Application host A<br/>Flask WSGI workers]
    EDGE --> B[Application host B<br/>Flask WSGI workers]
    A --> CAT[Versioned read-only application data]
    B --> CAT
    A --> GROQ[External Groq API]
    B --> GROQ
    A -. Only if server-side state or global limits are introduced .-> SHARED[Shared session / rate-limit store]
    B -. Only if server-side state or global limits are introduced .-> SHARED
```

This is an advanced scale-out option if multi-host availability or load is a real requirement. Cookie sessions can travel with requests, but all hosts must use the same securely configured Flask secret. Immutable catalogue files can be deployed with the same application version on each host. Redis is not currently needed for the catalogue or session state. A shared limiter might become necessary to enforce a global Groq concurrency/rate limit across hosts. A task queue such as Celery is not recommended unless the product adds durable, user-independent background jobs; current user turns need a synchronous reply.

## Concept comparison and priorities

| PDC concept | Application | Expected benefit | Complexity | Recommendation |
|---|---|---|---|---|
| Multithreading | Bounded WSGI threads for concurrent requests waiting on Groq | Better utilization during I/O waits; not expected to accelerate local CPU work | Low to medium | **Priority 2**, benchmark after multiprocess baseline |
| Multiprocessing | Multiple WSGI worker processes | Independent requests can run in parallel on multiple cores; process isolation | Medium; memory scales with worker count | **Priority 1**, the core PDC implementation |
| Async programming | Async HTTP client and ASGI-compatible deployment | More in-flight network waits per process if threads/processes are insufficient | High; serving and client lifecycle changes | **Priority 3 / optional**, only with evidence |
| Distributed task processing | Broker and background worker | No clear benefit for a response that must return in the current request | High operational complexity | **Do not implement initially** |
| Caching | Keep per-process immutable catalogue/index; profile cold start | Avoid repeated JSON parsing and token-index construction in a worker | Low; already present | **Existing optimization**; no distributed cache now |
| Concurrent user handling | Multi-process WSGI and bounded threads | Throughput and isolation under multiple active users | Medium | **Priority 1**, measured as the primary user-load scenario |

### Priority 1 — Essential

1. **Correct emergency behavior and preserve it under load.** Bypass Groq for emergency results and test that no external call occurs. Safety cannot trade away latency or correctness.
2. **Create a reproducible baseline and add timing boundaries.** Measure local processing, Groq wait, and end-to-end response separately before tuning.
3. **Run controlled multi-process WSGI tests.** This is a real, explainable process-level PDC demonstration. Compare one worker with measured multi-worker variants and verify functional equivalence.
4. **Remove or defer demonstrably unused startup work after call-site and regression checks.** This reduces noise and per-worker memory/startup cost before scaling processes; it is an optimization prerequisite, not itself PDC.

### Priority 2 — Important

1. **Bounded threaded WSGI comparison.** Especially relevant when Groq is enabled; retain only if throughput/latency improves without increased failures or API pressure.
2. **Load testing at growing concurrency.** Report p50/p95, throughput, CPU, memory, and errors; a worker-count claim without evidence is not a PDC result.

### Priority 3 — Advanced / optional

1. **Async Groq transport and ASGI-compatible serving.** Consider only if the simpler WSGI alternatives cannot meet a stated concurrency target.
2. **Multi-host deployment.** Demonstrates actual distributed deployment if the course requires it and infrastructure is available. Add shared infrastructure only for a demonstrated cross-host need.
3. **Redis/Celery.** Exclude unless future requirements introduce server-side shared state/global limits or durable background jobs, respectively.

## Trade-offs

- More processes improve isolation and CPU parallelism but consume additional memory and multiply startup loading.
- Threads help overlapping blocking network waits but do not deliver general CPU parallelism under the GIL; excessive threads increase contention and remote API pressure.
- Async can reduce per-wait thread occupancy, but increases integration complexity and does not remove external API latency or rate limits.
- Distributed deployment improves scale-out/fault-domain options but introduces network failures, deployment consistency, and shared-state choices that the present app does not need.
