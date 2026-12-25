"""Closed-loop HTTP load generator for the Anna Balla /chat endpoint.

Each virtual user behaves like one browser tab: it keeps its own session
cookie, sends one message, waits for the reply, then sends the next (so a
user never overlaps its own requests - matching the serialised frontend).
After a short scripted conversation the user drops its cookie and starts a
new conversation, which keeps the session size and workload stable.

Users are spread over several load-generator *processes* (each running
threads), so the client side is not limited by a single GIL.

Only synthetic, non-sensitive, non-emergency symptom text is sent.

    python -m app.benchmarks.loadgen --url http://127.0.0.1:8000 --users 10 --duration 15
"""

import argparse
import http.client
import json
import multiprocessing as mp
import re
import statistics
import threading
import time
from urllib.parse import urlparse

# Non-emergency scripts: every turn goes through symptom analysis, catalogue
# retrieval and (if enabled) one Groq call.
CONVERSATIONS = [
    ["I have a cough and runny nose", "It started two days ago", "I also have a mild fever"],
    ["I have a headache and feel tired", "It began yesterday evening", "It is getting a little better"],
    ["I have a sore throat", "Since this morning", "I also have a runny nose"],
    ["I have an itchy rash on my arm", "It started three days ago", "It is not spreading"],
]

_SERVER_TIMING = re.compile(r"(\w+);dur=([\d.]+)")


def percentile(sorted_values, pct):
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def _user_loop(host, port, start_at, measure_from, stop_at, user_index, timeout, out):
    conn = None
    cookie = None
    script = CONVERSATIONS[user_index % len(CONVERSATIONS)]
    turn = 0
    while time.time() < start_at:
        time.sleep(0.001)
    while time.time() < stop_at:
        if turn == len(script):
            turn, cookie = 0, None
        body = json.dumps({"message": script[turn]})
        # One TCP connection per request for every server configuration: sync
        # workers do not support keep-alive, so this keeps comparisons fair.
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if cookie:
            headers["Cookie"] = cookie
        t0 = time.perf_counter()
        status, server_timing, error = None, {}, None
        try:
            if conn is None:
                conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request("POST", "/chat", body=body, headers=headers)
            resp = conn.getresponse()
            resp.read()
            status = resp.status
            set_cookie = resp.getheader("Set-Cookie")
            if set_cookie:
                cookie = set_cookie.split(";", 1)[0]
            server_timing = {k: float(v) for k, v in _SERVER_TIMING.findall(resp.getheader("Server-Timing") or "")}
            conn.close()
            conn = None
        except Exception as exc:  # noqa: BLE001 - every failure is a data point
            error = type(exc).__name__
            if conn is not None:
                conn.close()
            conn = None
        latency = time.perf_counter() - t0
        done_wall = time.time()
        ok = status == 200
        # Count every request that COMPLETES inside the measurement window
        # (standard closed-loop throughput; avoids under-counting slow requests).
        if measure_from <= done_wall <= stop_at:
            out.append((ok, latency, status, error, server_timing.get("groq"), server_timing.get("app")))
        if ok:
            turn += 1
        else:
            turn, cookie = 0, None
    if conn is not None:
        conn.close()


def _process_main(host, port, user_ids, start_at, measure_from, stop_at, timeout, queue):
    results = []
    per_thread = {uid: [] for uid in user_ids}
    threads = [
        threading.Thread(target=_user_loop,
                         args=(host, port, start_at, measure_from, stop_at, uid, timeout, per_thread[uid]))
        for uid in user_ids
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for uid in user_ids:
        results.extend(per_thread[uid])
    queue.put(results)


def run_load(url, users, duration, warmup=2.0, processes=None, timeout=60.0):
    parsed = urlparse(url)
    host, port = parsed.hostname, parsed.port or 80
    processes = max(1, min(processes or 4, users))
    groups = [list(range(i, users, processes)) for i in range(processes)]
    start_at = time.time() + 1.0          # let every process spawn first
    measure_from = start_at + warmup
    stop_at = measure_from + duration
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_process_main,
                         args=(host, port, g, start_at, measure_from, stop_at, timeout, queue))
             for g in groups]
    for p in procs:
        p.start()
    samples = []
    for _ in procs:
        samples.extend(queue.get())
    for p in procs:
        p.join()
    return summarize(samples, duration, users)


def summarize(samples, duration, users):
    ok = [s for s in samples if s[0]]
    lat_ms = sorted(s[1] * 1000 for s in ok)
    groq_ms = [s[4] for s in ok if s[4] is not None]
    app_ms = [s[5] for s in ok if s[5] is not None]
    errors = {}
    for s in samples:
        if not s[0]:
            key = s[3] or f"HTTP {s[2]}"
            errors[key] = errors.get(key, 0) + 1
    return {
        "users": users,
        "duration_s": duration,
        "total_requests": len(samples),
        "successful_requests": len(ok),
        "failed_requests": len(samples) - len(ok),
        "errors": errors,
        "throughput_rps": len(ok) / duration if duration else 0.0,
        "latency_avg_ms": statistics.fmean(lat_ms) if lat_ms else None,
        "latency_median_ms": percentile(lat_ms, 50),
        "latency_p95_ms": percentile(lat_ms, 95),
        "latency_p99_ms": percentile(lat_ms, 99),
        "latency_max_ms": lat_ms[-1] if lat_ms else None,
        "server_groq_avg_ms": statistics.fmean(groq_ms) if groq_ms else None,
        "server_app_avg_ms": statistics.fmean(app_ms) if app_ms else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Closed-loop load generator for /chat")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_load(args.url, args.users, args.duration, args.warmup, args.processes), indent=2))


if __name__ == "__main__":
    main()
