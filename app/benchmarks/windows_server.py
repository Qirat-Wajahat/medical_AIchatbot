"""Single-process WSGI server for Windows-native benchmarks (no Gunicorn needed).

Modes:
  sequential  one request at a time (werkzeug BaseWSGIServer)
  pooled      bounded thread pool of --threads workers (mirrors Gunicorn gthread
              inside one process: concurrency is capped, no thread per request)
  threaded    werkzeug's thread-per-request server = what `python -m app`
              uses today (unbounded; measured only as a reference point)

    python -m app.benchmarks.windows_server --app-dir . --port 8100 --mode pooled --threads 8
"""

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from werkzeug.serving import BaseWSGIServer, ThreadedWSGIServer


class PooledWSGIServer(BaseWSGIServer):
    """Accept loop on the main thread; requests run on a fixed-size pool."""

    def __init__(self, *args, pool_size, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="wsgi")

    def process_request(self, request, client_address):
        self.pool.submit(self._handle, request, client_address)

    def _handle(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:  # noqa: BLE001
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app-dir", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode", choices=["sequential", "pooled", "threaded"], default="sequential")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64:
        sys.exit("--threads must be between 1 and 64")

    app_dir = os.path.abspath(args.app_dir)
    sys.path.insert(0, app_dir)
    os.chdir(app_dir)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    if os.path.isfile(os.path.join(app_dir, "app", "wsgi.py")):
        from app.wsgi import application
    else:                       # the original (pre-package) snapshot
        from wsgi import application

    if args.mode == "sequential":
        server = BaseWSGIServer("127.0.0.1", args.port, application)
    elif args.mode == "threaded":
        server = ThreadedWSGIServer("127.0.0.1", args.port, application)
    else:
        server = PooledWSGIServer("127.0.0.1", args.port, application, pool_size=args.threads)
    print(f"serving {args.mode} on {args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
