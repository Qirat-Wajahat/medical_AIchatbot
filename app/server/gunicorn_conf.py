"""Gunicorn configuration for Anna Balla (POSIX only: Linux, macOS or WSL2).

Run from the project directory:

    gunicorn -c app/server/gunicorn_conf.py                                   # one process per CPU, sync
    ANNA_WORKERS=4 gunicorn -c app/server/gunicorn_conf.py                    # 4 processes
    ANNA_WORKERS=2 ANNA_THREADS=8 gunicorn -c app/server/gunicorn_conf.py     # 2 processes x 8 threads

All knobs are environment variables; see worker_config.py.
Native Windows development is unchanged: `python -m app`.
"""

import os
import sys

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _HERE not in sys.path:
    # Appended (not prepended) so `--chdir` can point at another checkout of the app.
    sys.path.append(_HERE)

from dotenv import load_dotenv  # noqa: E402

from app.server import worker_config  # noqa: E402

# Load .env in the master first so a FLASK_SECRET_KEY defined there is the one
# every worker inherits (load_dotenv never overrides variables already set).
load_dotenv(os.path.join(_HERE, ".env"))
_secret_source = worker_config.ensure_shared_secret_key()

_settings = worker_config.build_settings()
bind = _settings["bind"]
workers = _settings["workers"]
threads = _settings["threads"]
worker_class = _settings["worker_class"]
timeout = _settings["timeout"]
graceful_timeout = _settings["graceful_timeout"]
keepalive = _settings["keepalive"]
max_requests = _settings["max_requests"]
max_requests_jitter = _settings["max_requests_jitter"]
preload_app = _settings["preload_app"]
accesslog = _settings["accesslog"]
loglevel = _settings["loglevel"]
wsgi_app = "app.wsgi:application"


def on_starting(server):
    server.log.info(
        "Anna Balla: %d worker process(es) x %d thread(s) [%s], max %d concurrent requests, "
        "timeout=%ss, preload=%s, secret key %s",
        workers, threads, worker_class, _settings["total_concurrency"], timeout,
        preload_app, _secret_source,
    )
    if _secret_source == "generated":
        server.log.warning(
            "FLASK_SECRET_KEY not set: generated one shared by all workers for this run; "
            "sessions will reset when the server restarts."
        )


def post_fork(server, worker):
    server.log.info("Worker spawned (pid %s)", worker.pid)


def worker_abort(worker):
    # Called when the master kills a worker that exceeded `timeout`.
    worker.log.warning("Worker %s aborted after exceeding the %ss timeout", worker.pid, timeout)


def child_exit(server, worker):
    server.log.info("Worker %s exited; the master will replace it if still running", worker.pid)
