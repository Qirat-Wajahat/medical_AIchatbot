"""Optional, rate-limited benchmark of the REAL Groq API (kept apart from mock results).

It measures only the external-API leg (app.ai.groq_responder) with a fixed,
synthetic, non-sensitive symptom context - no user data is sent. Requests are
sequential by default and spaced by --interval seconds to stay well inside rate
limits. The API key is read from the environment / .env and never printed.

    python -m app.benchmarks.live_groq_bench --requests 10 --interval 3 --confirm-live

Results are tagged source="live" and written to benchmarks/results/live_groq.jsonl.
"""

import argparse
import json
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

SYNTHETIC_CONVERSATION = [{"role": "user", "text": "I have a cough and runny nose since yesterday"}]
SYNTHETIC_CONTEXT = {
    "confirmed_symptoms": ["cough", "runny nose"], "negated_symptoms": [], "suspected_symptoms": [],
    "duration": "since yesterday", "emergency_signals": [], "suspected_emergency_signals": [],
    "follow_up_questions": [{"topic": "fever", "question": "Have you had a fever?"}],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between request starts")
    parser.add_argument("--confirm-live", action="store_true", help="required: uses your Groq quota")
    parser.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results", "live_groq.jsonl"))
    args = parser.parse_args()
    if not args.confirm_live:
        sys.exit("Refusing to call the live Groq API without --confirm-live.")
    if not 1 <= args.requests <= 50 or args.interval < 1.0:
        sys.exit("Use 1-50 requests and an interval of at least 1 second.")

    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, ".env"))
    os.environ.pop("GROQ_API_URL", None)          # never a mock in the live benchmark
    from app.ai import groq_responder
    if not groq_responder.is_enabled():
        sys.exit("Groq is not enabled (GROQ_LLM_ENABLED / GROQ_API_KEY).")

    latencies, ok = [], 0
    for i in range(args.requests):
        started = time.perf_counter()
        reply = groq_responder.generate_conversational_response(SYNTHETIC_CONVERSATION, SYNTHETIC_CONTEXT)
        elapsed = groq_responder.last_call_seconds() or (time.perf_counter() - started)
        latencies.append(elapsed * 1000)
        ok += bool(reply)
        print(f"request {i + 1}/{args.requests}: {elapsed * 1000:7.1f} ms {'ok' if reply else 'fallback'}",
              flush=True)
        time.sleep(max(0.0, args.interval - (time.perf_counter() - started)))

    ordered = sorted(latencies)
    record = {
        "source": "live", "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "requests": args.requests, "successful": ok, "fallbacks": args.requests - ok,
        "latency_avg_ms": statistics.fmean(ordered), "latency_median_ms": statistics.median(ordered),
        "latency_min_ms": ordered[0], "latency_max_ms": ordered[-1],
        "latency_p95_ms": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
        "stats": groq_responder.get_stats(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
