"""Run the PDC experiment matrix against real Gunicorn servers (Linux / WSL2).

For every (process x thread configuration, Groq mode) it:
  1. starts the local mock Groq server with a fixed simulated latency
     (or disables Groq entirely for the "off" mode),
  2. starts Gunicorn with that configuration and measures time-to-ready,
  3. records idle memory of the master and of every worker (RSS, USS, PSS),
  4. for every concurrent-user level runs the closed-loop load generator while
     sampling CPU utilisation of the server process tree and of the machine,
  5. appends one JSON record per run to the results file.

Experiments (select with --experiments):
  A  sequential baseline   1 process  x 1 thread  (sync)
  B  multiprocessing       2,3,4 processes x 1 thread (sync)
  C  multithreading        1 process x 4,8,16 threads (gthread)
  D  combined              2x4, 4x4, 2x8 (gthread)

Examples:
  python -m app.benchmarks.run_matrix --preset quick
  python -m app.benchmarks.run_matrix --experiments A,B --groq off,0 --users 1,5,10,20,50
  python -m app.benchmarks.run_matrix --experiments A,B --groq off --app-dir /tmp/original --app-label original

Every record is tagged source="mock" or source="local-only"; live Groq results
come only from app/benchmarks/live_groq_bench.py and are never mixed in here.
"""

import argparse
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import psutil

from app.benchmarks import mock_groq
from app.benchmarks.loadgen import run_load

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXPERIMENTS = {
    "A": [(1, 1)],
    "B": [(2, 1), (3, 1), (4, 1)],
    "C": [(1, 4), (1, 8), (1, 16)],
    "D": [(2, 4), (4, 4), (2, 8)],
}
PRESETS = {
    "quick": dict(experiments="A,B,C,D", groq="0,1000", users="1,10,50", duration=8, warmup=2),
    "full": dict(experiments="A,B,C,D", groq="off,0,500,1000,2000", users="1,5,10,20,50",
                 duration=15, warmup=3),
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_ok(url, timeout=1.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def proc_memory(proc):
    try:
        info = proc.memory_full_info()
        pss = getattr(info, "pss", None)          # Linux only
        return {"rss_mb": info.rss / 2**20, "uss_mb": info.uss / 2**20,
                "pss_mb": pss / 2**20 if pss is not None else None}
    except (psutil.Error, AttributeError):
        info = proc.memory_info()
        return {"rss_mb": info.rss / 2**20, "uss_mb": None, "pss_mb": None}


def tree_memory(master):
    workers = master.children(recursive=True)
    m = proc_memory(master)
    ws = [proc_memory(w) for w in workers]

    def total(key):
        vals = [m[key]] + [w[key] for w in ws]
        return None if any(v is None for v in vals) else sum(vals)

    return {
        "master": m,
        "workers": ws,
        "worker_count": len(ws),
        "total_rss_mb": total("rss_mb"),
        "total_uss_mb": total("uss_mb"),
        "total_pss_mb": total("pss_mb"),
        "avg_worker_rss_mb": sum(w["rss_mb"] for w in ws) / len(ws) if ws else None,
        "avg_worker_pss_mb": (sum(w["pss_mb"] for w in ws) / len(ws)
                              if ws and all(w["pss_mb"] is not None for w in ws) else None),
    }


class CpuSampler(threading.Thread):
    """Samples CPU% of the server process tree and of the whole machine."""

    def __init__(self, master, interval=0.5):
        super().__init__(daemon=True)
        self.master, self.interval = master, interval
        self.stop_event = threading.Event()
        self.tree, self.system, self.rss = [], [], []

    def run(self):
        procs = {}
        psutil.cpu_percent(None)
        while not self.stop_event.wait(self.interval):
            try:
                current = [self.master] + self.master.children(recursive=True)
            except psutil.Error:
                break
            total, rss = 0.0, 0.0
            for p in current:
                try:
                    if p.pid not in procs:
                        procs[p.pid] = p
                        p.cpu_percent(None)   # prime
                        continue
                    total += procs[p.pid].cpu_percent(None)
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            self.tree.append(total)
            self.rss.append(rss / 2**20)
            self.system.append(psutil.cpu_percent(None))

    def result(self):
        avg = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
        return {
            "server_cpu_avg_pct": avg(self.tree),     # 100 = one fully busy core
            "server_cpu_max_pct": max(self.tree) if self.tree else None,
            "system_cpu_avg_pct": avg(self.system),   # 100 = every core busy
            "server_rss_max_mb": max(self.rss) if self.rss else None,
        }


def start_server(app_dir, workers, threads, port, groq_mode, mock_port, preload):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("GROQ_", "ANNA_")):
            env.pop(key)
    env.update({
        "ANNA_BIND": f"127.0.0.1:{port}",
        "ANNA_WORKERS": str(workers),
        "ANNA_THREADS": str(threads),
        "ANNA_MAX_REQUESTS": "0",            # no worker recycling mid-measurement
        "ANNA_PRELOAD": "1" if preload else "0",
        "ANNA_LOG_LEVEL": "warning",
        "ANNA_BENCHMARK_INSTRUMENTATION": "1",
        "ANNA_RATE_LIMIT": "0",             # all load comes from one address
        "FLASK_SECRET_KEY": secrets.token_urlsafe(32),
        "DISABLE_NLTK_DOWNLOADS": "1",       # no network at startup (original code downloads NLTK data)
        "PYTHONUNBUFFERED": "1",
    })
    if groq_mode == "off":
        env["GROQ_LLM_ENABLED"] = "0"
    else:
        env.update({
            "GROQ_LLM_ENABLED": "1",
            "GROQ_API_KEY": "bench-not-a-real-key",
            "GROQ_API_URL": f"http://127.0.0.1:{mock_port}/openai/v1/chat/completions",
            # Each thread may hold one call; never reject or trip the breaker in benchmarks.
            "GROQ_MAX_CONCURRENCY": str(threads),
            "GROQ_BREAKER_THRESHOLD": "100",
            "GROQ_TIMEOUT_SECONDS": "30",
        })
    cmd = [sys.executable, "-m", "gunicorn", "-c", os.path.join(REPO, "app", "server", "gunicorn_conf.py"),
           "--chdir", app_dir,
           "app.wsgi:application" if os.path.exists(os.path.join(app_dir, "app", "wsgi.py")) else "wsgi:application"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, env=env, cwd=app_dir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    master = psutil.Process(proc.pid)
    deadline = time.time() + 120
    base = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("gunicorn exited:\n" + proc.stderr.read().decode(errors="replace"))
        ready = http_ok(base + "/healthz") or http_ok(base + "/")
        if ready and len(master.children()) >= workers:
            # Wait for every worker to have imported the app (it answers /healthz).
            break
        time.sleep(0.05)
    else:
        proc.kill()
        raise RuntimeError("gunicorn did not become ready")
    first_ready = time.perf_counter() - t0
    # All workers loaded: worker RSS stops growing. Probe until N distinct PIDs answer
    # (only possible with /healthz) or until RSS is stable.
    pids, probe_deadline = set(), time.time() + 30
    while len(pids) < workers and time.time() < probe_deadline:
        try:
            with urllib.request.urlopen(base + "/healthz", timeout=2) as r:
                pids.add(json.loads(r.read())["worker_pid"])
        except Exception:  # noqa: BLE001 - original code has no /healthz
            break
    if len(pids) < workers:
        # No /healthz (original code): wait until every worker's RSS stops growing,
        # i.e. each has finished importing the application.
        last, stable_since = None, time.time()
        while time.time() < probe_deadline + 60:
            try:
                rss = tuple(c.memory_info().rss // 2**20 for c in master.children())
            except psutil.Error:
                rss = None
            if rss != last:
                last, stable_since = rss, time.time()
            elif time.time() - stable_since > 1.5:
                break
            time.sleep(0.1)
    all_ready = time.perf_counter() - t0
    time.sleep(1.0)
    return proc, master, {"time_to_first_ready_s": first_ready, "time_to_all_workers_ready_s": all_ready,
                          "distinct_worker_pids_seen": len(pids)}


def stop_server(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    if os.name == "nt":
        sys.exit("Gunicorn needs a POSIX OS. Run this inside WSL2/Linux (see app/benchmarks/wsl_setup.sh).")
    parser = argparse.ArgumentParser(description="PDC experiment matrix")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--experiments", default="A,B,C,D")
    parser.add_argument("--groq", default="off,0,500,1000,2000",
                        help="comma list: off (Groq disabled) or simulated latency in ms")
    parser.add_argument("--users", default="1,5,10,20,50")
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--warmup", type=float, default=3)
    parser.add_argument("--loadgen-processes", type=int, default=4)
    parser.add_argument("--preload", choices=["0", "1", "both"], default="0")
    parser.add_argument("--app-dir", default=REPO)
    parser.add_argument("--app-label", default="optimized")
    parser.add_argument("--out", default=os.path.join(REPO, "benchmarks", "results", "matrix.jsonl"))
    args = parser.parse_args()
    if args.preset:
        for key, value in PRESETS[args.preset].items():
            setattr(args, key, value)

    configs = []
    for exp in [e.strip().upper() for e in args.experiments.split(",") if e.strip()]:
        configs += [(exp, w, t) for w, t in EXPERIMENTS[exp]]
    groq_modes = [g.strip() for g in args.groq.split(",") if g.strip()]
    user_levels = [int(u) for u in args.users.split(",")]
    preloads = [False, True] if args.preload == "both" else [args.preload == "1"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    machine = {"platform": platform.platform(), "python": platform.python_version(),
               "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
               "memory_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    print(json.dumps({"run_id": run_id, "machine": machine}), flush=True)

    for preload in preloads:
        for groq_mode in groq_modes:
            mock = None
            mock_port = free_port()
            if groq_mode != "off":
                mock = mock_groq.start(mock_port, float(groq_mode))
            try:
                for exp, workers, threads in configs:
                    port = free_port()
                    proc, master, startup = start_server(args.app_dir, workers, threads, port,
                                                         groq_mode, mock_port, preload)
                    try:
                        idle_memory = tree_memory(master)
                        for users in user_levels:
                            sampler = CpuSampler(master)
                            sampler.start()
                            load = run_load(f"http://127.0.0.1:{port}", users, args.duration,
                                            args.warmup, args.loadgen_processes)
                            sampler.stop_event.set()
                            sampler.join()
                            record = {
                                "run_id": run_id, "experiment": exp, "app": args.app_label,
                                "source": "local-only" if groq_mode == "off" else "mock",
                                "groq_mode": groq_mode,
                                "mock_latency_ms": None if groq_mode == "off" else float(groq_mode),
                                "workers": workers, "threads": threads,
                                "worker_class": "sync" if threads == 1 else "gthread",
                                "preload": preload, "max_concurrency": workers * threads,
                                **load, **sampler.result(), "startup": startup,
                                "idle_memory": idle_memory,
                                "loaded_memory": tree_memory(master), "machine": machine,
                            }
                            with open(args.out, "a", encoding="utf-8") as fh:
                                fh.write(json.dumps(record) + "\n")
                            print(f"[{exp}] app={args.app_label} groq={groq_mode:>5} preload={int(preload)} "
                                  f"w={workers} t={threads:<2} users={users:<3} "
                                  f"rps={load['throughput_rps']:8.2f} p50={load['latency_median_ms'] or 0:8.1f}ms "
                                  f"p95={load['latency_p95_ms'] or 0:8.1f}ms fail={load['failed_requests']} "
                                  f"cpu={record['server_cpu_avg_pct'] or 0:5.0f}%", flush=True)
                    finally:
                        stop_server(proc)
            finally:
                if mock:
                    mock.shutdown()


if __name__ == "__main__":
    main()
