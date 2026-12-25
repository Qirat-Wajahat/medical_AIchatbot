"""Windows-native concurrency benchmark (single process: sequential vs threads).

This is the part of the PDC study that runs on Windows without Gunicorn. It
measures THREAD-based concurrency inside one process; multi-PROCESS scaling is
measured with Gunicorn on Linux (run_matrix.py / GitHub Actions). Records are
tagged server="windows-werkzeug" so they are never confused with Gunicorn runs.

    .venv\\Scripts\\python -m app.benchmarks.windows_bench --groq off,0,500,1000 --users 1,10,20,50
    .venv\\Scripts\\python -m app.benchmarks.windows_bench --app-dir <original snapshot> --app-label original --groq off
"""

import argparse
import json
import os
import platform
import secrets
import subprocess
import sys
import time

import psutil

from app.benchmarks import mock_groq
from app.benchmarks.loadgen import run_load
from app.benchmarks.run_matrix import REPO, CpuSampler, free_port, http_ok, tree_memory

# (label, mode, threads). "sequential" is the 1x1 baseline used for speedup.
SERVER_MODES = [
    ("sequential", "sequential", 1),
    ("pooled-4", "pooled", 4),
    ("pooled-8", "pooled", 8),
    ("pooled-16", "pooled", 16),
    ("threaded-unbounded", "threaded", 0),
]


def start(app_dir, mode, threads, port, groq_mode, mock_port):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GROQ_", "ANNA_"))}
    env.update({"FLASK_SECRET_KEY": secrets.token_urlsafe(32), "DISABLE_NLTK_DOWNLOADS": "1",
                "ANNA_BENCHMARK_INSTRUMENTATION": "1",
        "ANNA_RATE_LIMIT": "0",             # all load comes from one address "PYTHONUNBUFFERED": "1"})
    if groq_mode == "off":
        env["GROQ_LLM_ENABLED"] = "0"
    else:
        env.update({"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "bench-not-a-real-key",
                    "GROQ_API_URL": f"http://127.0.0.1:{mock_port}/openai/v1/chat/completions",
                    "GROQ_MAX_CONCURRENCY": "64", "GROQ_BREAKER_THRESHOLD": "100"})
    cmd = [sys.executable, "-m", "app.benchmarks.windows_server", "--app-dir", app_dir,
           "--port", str(port), "--mode", mode, "--threads", str(max(threads, 1))]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode(errors="replace"))
        if http_ok(base + "/healthz") or http_ok(base + "/"):
            break
        time.sleep(0.05)
    else:
        proc.kill()
        raise RuntimeError("server did not start")
    ready = time.perf_counter() - t0
    time.sleep(0.5)
    return proc, psutil.Process(proc.pid), ready


def main():
    parser = argparse.ArgumentParser(description="Windows single-process concurrency benchmark")
    parser.add_argument("--groq", default="off,0,500,1000")
    parser.add_argument("--users", default="1,10,20,50")
    parser.add_argument("--modes", default=",".join(m[0] for m in SERVER_MODES))
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--loadgen-processes", type=int, default=4)
    parser.add_argument("--app-dir", default=REPO)
    parser.add_argument("--app-label", default="optimized")
    parser.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results", "windows.jsonl"))
    args = parser.parse_args()

    wanted = {m.strip() for m in args.modes.split(",")}
    modes = [m for m in SERVER_MODES if m[0] in wanted]
    users_levels = [int(u) for u in args.users.split(",")]
    run_id = "win-" + time.strftime("%Y%m%d-%H%M%S")
    machine = {"platform": platform.platform(), "python": platform.python_version(),
               "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
               "memory_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(json.dumps({"run_id": run_id, "machine": machine}), flush=True)

    for groq_mode in [g.strip() for g in args.groq.split(",") if g.strip()]:
        mock_port = free_port()
        mock = mock_groq.start(mock_port, float(groq_mode)) if groq_mode != "off" else None
        try:
            for label, mode, threads in modes:
                port = free_port()
                proc, master, ready = start(os.path.abspath(args.app_dir), mode, threads, port,
                                            groq_mode, mock_port)
                try:
                    idle = tree_memory(master)
                    for users in users_levels:
                        sampler = CpuSampler(master)
                        sampler.start()
                        load = run_load(f"http://127.0.0.1:{port}", users, args.duration,
                                        args.warmup, args.loadgen_processes)
                        sampler.stop_event.set()
                        sampler.join()
                        record = {
                            "run_id": run_id, "experiment": "W", "server": "windows-werkzeug",
                            "server_mode": label, "app": args.app_label,
                            "source": "local-only" if groq_mode == "off" else "mock",
                            "groq_mode": groq_mode,
                            "mock_latency_ms": None if groq_mode == "off" else float(groq_mode),
                            "workers": 1, "threads": threads if threads else 0,
                            "worker_class": label, "preload": False,
                            "max_concurrency": threads if threads else None,
                            **load, **sampler.result(),
                            "startup": {"time_to_first_ready_s": ready, "time_to_all_workers_ready_s": ready},
                            "idle_memory": idle, "loaded_memory": tree_memory(master), "machine": machine,
                        }
                        with open(args.out, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(record) + "\n")
                        print(f"[W] app={args.app_label} groq={groq_mode:>5} {label:<18} users={users:<3} "
                              f"rps={load['throughput_rps']:8.2f} p50={load['latency_median_ms'] or 0:8.1f}ms "
                              f"p95={load['latency_p95_ms'] or 0:8.1f}ms fail={load['failed_requests']} "
                              f"cpu={record['server_cpu_avg_pct'] or 0:5.0f}%", flush=True)
                finally:
                    proc.terminate()
                    proc.wait(timeout=30)
        finally:
            if mock:
                mock.shutdown()


if __name__ == "__main__":
    main()
