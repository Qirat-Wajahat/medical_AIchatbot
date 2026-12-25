"""Run the test suite in parallel. Test classes of one file share a process, up to GROUP_SIZE tests each.

    python -m app.tools.run_tests
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from app import ROOT_DIR

ENV = {**os.environ, "GROQ_LLM_ENABLED": "0", "DISABLE_NLTK_DOWNLOADS": "1", "FLASK_SECRET_KEY": "tests-only"}


GROUP_SIZE = 24


def _run(targets: list[str]):
    done = subprocess.run([sys.executable, "-m", "unittest", *targets], cwd=ROOT_DIR, env=ENV, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    count = re.search(r"^Ran (\d+)", done.stderr, re.MULTILINE)
    return " ".join(targets), done.returncode, int(count[1]) if count else 0, done.stderr


def main() -> int:
    os.environ.update(ENV)
    names = [f[:-3] for f in sorted(os.listdir(os.path.join(ROOT_DIR, "app", "tests"))) if f.startswith("test_")]
    classes: dict[str, int] = {}

    def walk(suite):
        for item in suite:
            if isinstance(item, unittest.TestSuite):
                walk(item)
            elif type(item).__name__ == "_FailedTest":
                classes[f"app.tests.{item._testMethodName}"] = 1
            else:
                name = f"{type(item).__module__}.{type(item).__qualname__}"
                classes[name] = classes.get(name, 0) + 1

    walk(unittest.defaultTestLoader.loadTestsFromNames([f"app.tests.{n}" for n in names]))
    groups, sizes = [], []
    for name, size in classes.items():
        same_file = groups and groups[-1][0].rsplit(".", 1)[0] == name.rsplit(".", 1)[0]
        if same_file and sizes[-1] + size <= GROUP_SIZE:
            groups[-1].append(name)
            sizes[-1] += size
        else:
            groups.append([name])
            sizes.append(size)
    groups = [g for _, g in sorted(zip(sizes, groups), key=lambda pair: -pair[0])]     # longest first
    started, total, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max(2, min(8, (os.cpu_count() or 2) - 1))) as pool:
        for target, code, count, log in pool.map(_run, groups):
            total += count
            if code:
                failed += 1
                print(f"\n==== {target}\n{log}")
    print(f"{total} tests in {len(classes)} classes ({len(groups)} processes), {failed} process(es) failed, {time.time() - started:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
