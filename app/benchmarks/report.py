"""Summarise run_matrix results: throughput, latency, speedup and efficiency.

    python -m app.benchmarks.report benchmarks/results/matrix.jsonl [--csv out.csv] [--run-id ID]

Definitions (always within the same app version, Groq mode, preload setting
and number of concurrent users, i.e. an equivalent workload):

  speedup(N processes)       = throughput(N x 1) / throughput(1 x 1)
  parallel efficiency        = speedup / N processes
  speedup(threaded config)   = throughput(W x T) / throughput(1 x 1)
  efficiency per process     = speedup / W
  efficiency per exec. unit  = speedup / (W x T)   (threads are concurrency
                               units, not CPU-parallel units, because of the GIL)

Throughput (requests/second across all users) is not the same thing as the
latency of one request; both are reported.
"""

import argparse
import csv
import json
from collections import defaultdict


def load(path, run_id=None):
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if run_id:
        rows = [r for r in rows if r["run_id"] == run_id]
    return rows


def enrich(rows):
    baseline = {}
    for r in rows:
        if r["workers"] == 1 and r["threads"] == 1:
            baseline[(r["run_id"], r["app"], r["groq_mode"], r["preload"], r["users"])] = r["throughput_rps"]
    for r in rows:
        base = baseline.get((r["run_id"], r["app"], r["groq_mode"], r["preload"], r["users"]))
        r["speedup"] = (r["throughput_rps"] / base) if base else None
        r["efficiency_per_process"] = r["speedup"] / r["workers"] if r["speedup"] else None
        units = r["workers"] * r["threads"]
        r["efficiency_per_unit"] = r["speedup"] / units if r["speedup"] and units else None
    return rows


def _fmt(value, spec):
    return format(value, spec) if isinstance(value, (int, float)) else "-"


def print_tables(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("server", "gunicorn"), r["app"], r["source"], r["groq_mode"], r["preload"])].append(r)
    for (server, app, source, groq, preload), items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        print(f"\n=== server={server} app={app} source={source} groq={groq}"
              f"{'' if groq == 'off' else 'ms simulated'} preload={preload} ===")
        print(f"{'config':>18} {'users':>5} {'ok':>6} {'fail':>4} {'rps':>8} {'avg':>8} {'p50':>8} "
              f"{'p95':>8} {'p99':>8} {'speedup':>7} {'eff/proc':>8} {'eff/unit':>8} {'cpu%':>5} "
              f"{'sys%':>5} {'RSS MB':>7} {'PSS MB':>7}")
        for r in sorted(items, key=lambda x: (x["workers"], x["threads"], x["users"])):
            idle = r.get("idle_memory") or {}
            cfg = r.get("server_mode") or f"{r['workers']}p x {r['threads']}t"
            print(f"{cfg:>18} {r['users']:>5} {r['successful_requests']:>6} "
                  f"{r['failed_requests']:>4} {_fmt(r['throughput_rps'], '8.2f')} "
                  f"{_fmt(r['latency_avg_ms'], '8.1f')} {_fmt(r['latency_median_ms'], '8.1f')} "
                  f"{_fmt(r['latency_p95_ms'], '8.1f')} {_fmt(r['latency_p99_ms'], '8.1f')} "
                  f"{_fmt(r['speedup'], '7.2f')} {_fmt(r['efficiency_per_process'], '8.2f')} "
                  f"{_fmt(r['efficiency_per_unit'], '8.2f')} {_fmt(r['server_cpu_avg_pct'], '5.0f')} "
                  f"{_fmt(r['system_cpu_avg_pct'], '5.0f')} {_fmt(idle.get('total_rss_mb'), '7.1f')} "
                  f"{_fmt(idle.get('total_pss_mb'), '7.1f')}")


CSV_FIELDS = [
    "run_id", "experiment", "server", "server_mode", "app", "source", "groq_mode", "mock_latency_ms", "preload", "workers",
    "threads", "worker_class", "max_concurrency", "users", "duration_s", "total_requests",
    "successful_requests", "failed_requests", "throughput_rps", "latency_avg_ms", "latency_median_ms",
    "latency_p95_ms", "latency_p99_ms", "latency_max_ms", "server_app_avg_ms", "server_groq_avg_ms",
    "speedup", "efficiency_per_process", "efficiency_per_unit", "server_cpu_avg_pct",
    "server_cpu_max_pct", "system_cpu_avg_pct", "server_rss_max_mb",
    "idle_total_rss_mb", "idle_total_pss_mb", "idle_avg_worker_rss_mb", "idle_avg_worker_pss_mb",
    "idle_master_rss_mb", "time_to_first_ready_s", "time_to_all_workers_ready_s",
]


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            idle = r.get("idle_memory") or {}
            flat = dict(r)
            flat.update({
                "idle_total_rss_mb": idle.get("total_rss_mb"),
                "idle_total_pss_mb": idle.get("total_pss_mb"),
                "idle_avg_worker_rss_mb": idle.get("avg_worker_rss_mb"),
                "idle_avg_worker_pss_mb": idle.get("avg_worker_pss_mb"),
                "idle_master_rss_mb": (idle.get("master") or {}).get("rss_mb"),
                "time_to_first_ready_s": (r.get("startup") or {}).get("time_to_first_ready_s"),
                "time_to_all_workers_ready_s": (r.get("startup") or {}).get("time_to_all_workers_ready_s"),
            })
            writer.writerow(flat)


def main():
    parser = argparse.ArgumentParser(description="Summarise benchmark results")
    parser.add_argument("path")
    parser.add_argument("--csv")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    rows = enrich(load(args.path, args.run_id))
    print_tables(rows)
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
