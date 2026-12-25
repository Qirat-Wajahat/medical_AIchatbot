"""Measure application import (startup) time and resident memory.

Each repetition starts a fresh Python interpreter, imports the WSGI entry
point from ``--app-dir`` and reports:

* interpreter_rss_mb  - RSS of the bare interpreter before importing the app
* import_seconds      - wall time of ``import wsgi`` (Flask app construction,
                        catalogue loading, and any eager initialisation)
* rss_after_import_mb - RSS once the application object exists

Usage:
    python -m app.benchmarks.startup_profile --app-dir . --runs 7 --label optimized
    python -m app.benchmarks.startup_profile --app-dir <baseline checkout> --label original
"""

import argparse
import json
import os
import statistics
import subprocess
import sys

_CHILD = r"""
import json, os, sys, time
import psutil
app_dir = sys.argv[1]
sys.path.insert(0, app_dir)
os.chdir(app_dir)
proc = psutil.Process()
rss0 = proc.memory_info().rss
t0 = time.perf_counter()
import importlib
importlib.import_module("app.wsgi" if os.path.exists("app/wsgi.py") else "wsgi")
t1 = time.perf_counter()
rss1 = proc.memory_info().rss
mods = sorted(m for m in sys.modules if m.split('.')[0] in {'nltk', 'utils', 'models'})
print(json.dumps({
    "import_seconds": t1 - t0,
    "interpreter_rss_mb": rss0 / 2**20,
    "rss_after_import_mb": rss1 / 2**20,
    "nltk_loaded": any(m == 'nltk' for m in mods),
    "legacy_modules_loaded": mods[:12],
}))
"""


def profile(app_dir: str, runs: int, env_overrides: dict | None = None) -> dict:
    env = dict(os.environ)
    # Never use a real key or reach Groq while profiling startup.
    env["GROQ_LLM_ENABLED"] = "0"
    env.pop("GROQ_API_KEY", None)
    env.update(env_overrides or {})
    samples = []
    for _ in range(runs):
        out = subprocess.run(
            [sys.executable, "-c", _CHILD, os.path.abspath(app_dir)],
            capture_output=True, text=True, env=env, check=True,
        )
        samples.append(json.loads(out.stdout.strip().splitlines()[-1]))
    times = [s["import_seconds"] for s in samples]
    rss = [s["rss_after_import_mb"] for s in samples]
    return {
        "app_dir": os.path.abspath(app_dir),
        "runs": runs,
        "import_seconds_median": statistics.median(times),
        "import_seconds_min": min(times),
        "import_seconds_max": max(times),
        "interpreter_rss_mb_median": statistics.median(s["interpreter_rss_mb"] for s in samples),
        "rss_after_import_mb_median": statistics.median(rss),
        "nltk_loaded": samples[-1]["nltk_loaded"],
        "legacy_modules_loaded": samples[-1]["legacy_modules_loaded"],
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app-dir", default=".")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", help="optional JSON output path")
    parser.add_argument("--disable-nltk-downloads", action="store_true",
                        help="set DISABLE_NLTK_DOWNLOADS=1 (removes network from the original startup)")
    args = parser.parse_args()
    overrides = {"DISABLE_NLTK_DOWNLOADS": "1"} if args.disable_nltk_downloads else {}
    result = profile(args.app_dir, args.runs, overrides)
    result["label"] = args.label
    result["env_overrides"] = overrides
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
