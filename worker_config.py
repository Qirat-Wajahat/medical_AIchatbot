"""Process / thread configuration for serving Anna Balla with Gunicorn.

Pure functions only (no Gunicorn import), so the rules are unit-testable on
Windows, where Gunicorn itself cannot run.

Environment variables (all optional):

  ANNA_BIND               listen address                    default 127.0.0.1:8000
  ANNA_WORKERS            worker processes                  default = usable CPUs (1..16)
  ANNA_THREADS            threads per worker                default 1 (1..32)
  ANNA_WORKER_CLASS       sync | gthread                    default: sync if threads == 1 else gthread
  ANNA_WORKER_TIMEOUT     seconds before a silent worker is killed and replaced
                          (always kept above GROQ_TIMEOUT_SECONDS)   default 60
  ANNA_GRACEFUL_TIMEOUT   seconds to finish in-flight requests on restart   default 30
  ANNA_KEEPALIVE          HTTP keep-alive seconds           default 5
  ANNA_MAX_REQUESTS       recycle a worker after N requests (0 = never)     default 1000
  ANNA_MAX_REQUESTS_JITTER  random spread so workers don't recycle together default 100
  ANNA_PRELOAD            1 = import the app in the master before forking   default 0
  ANNA_ACCESS_LOG         access log target ("-" = stdout)  default off
  ANNA_LOG_LEVEL          Gunicorn log level                default info
"""

import os

MAX_WORKERS = 16
MAX_THREADS = 32
VALID_WORKER_CLASSES = {"sync", "gthread"}


def usable_cpus() -> int:
    """CPUs this process may run on (respects container / affinity limits)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _int(env, name, default, low, high):
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _flag(env, name, default=False):
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def groq_timeout_seconds(env) -> float:
    # Mirrors services.groq_responder: bounded to [3, 30] seconds.
    try:
        return max(3.0, min(float(env.get("GROQ_TIMEOUT_SECONDS", "15")), 30.0))
    except (TypeError, ValueError):
        return 15.0


def build_settings(env=None, cpu_count=None) -> dict:
    """Return validated Gunicorn settings derived from environment variables."""
    env = os.environ if env is None else env
    cpus = cpu_count if cpu_count is not None else usable_cpus()

    workers = _int(env, "ANNA_WORKERS", min(max(1, cpus), MAX_WORKERS), 1, MAX_WORKERS)
    threads = _int(env, "ANNA_THREADS", 1, 1, MAX_THREADS)

    worker_class = (env.get("ANNA_WORKER_CLASS") or "").strip().lower()
    if not worker_class:
        worker_class = "sync" if threads == 1 else "gthread"
    if worker_class not in VALID_WORKER_CLASSES:
        raise ValueError(f"ANNA_WORKER_CLASS must be one of {sorted(VALID_WORKER_CLASSES)}")
    if worker_class == "sync" and threads > 1:
        # Gunicorn would silently switch to gthread; make that explicit instead.
        raise ValueError("ANNA_THREADS > 1 requires ANNA_WORKER_CLASS=gthread")

    # A worker blocked on a slow-but-bounded Groq call must not be killed by
    # the master's heartbeat timeout; keep a margin above the Groq timeout.
    min_timeout = int(groq_timeout_seconds(env)) + 10
    timeout = max(_int(env, "ANNA_WORKER_TIMEOUT", 60, 5, 600), min_timeout)

    access_log = (env.get("ANNA_ACCESS_LOG") or "").strip() or None

    return {
        "bind": [(env.get("ANNA_BIND") or "127.0.0.1:8000").strip()],
        "workers": workers,
        "threads": threads,
        "worker_class": worker_class,
        "timeout": timeout,
        "graceful_timeout": _int(env, "ANNA_GRACEFUL_TIMEOUT", 30, 1, 600),
        "keepalive": _int(env, "ANNA_KEEPALIVE", 5, 0, 120),
        "max_requests": _int(env, "ANNA_MAX_REQUESTS", 1000, 0, 10_000_000),
        "max_requests_jitter": _int(env, "ANNA_MAX_REQUESTS_JITTER", 100, 0, 100_000),
        "preload_app": _flag(env, "ANNA_PRELOAD", False),
        "accesslog": access_log,
        "loglevel": (env.get("ANNA_LOG_LEVEL") or "info").strip().lower(),
        "total_concurrency": workers * threads,
    }


def ensure_shared_secret_key(env=None, generate=None) -> str:
    """Make sure every worker signs sessions with the same FLASK_SECRET_KEY.

    Signed-cookie sessions only work across workers if they all share one key.
    If none is configured, a random key is generated ONCE in the Gunicorn
    master and inherited by every forked worker (sessions then reset when the
    server restarts). Set ANNA_REQUIRE_SECRET_KEY=1 to refuse to start instead.
    Returns "configured" or "generated".
    """
    env = os.environ if env is None else env
    if (env.get("FLASK_SECRET_KEY") or "").strip():
        return "configured"
    if _flag(env, "ANNA_REQUIRE_SECRET_KEY", False):
        raise RuntimeError("FLASK_SECRET_KEY is not set and ANNA_REQUIRE_SECRET_KEY=1")
    if generate is None:
        import secrets
        generate = lambda: secrets.token_urlsafe(48)  # noqa: E731
    env["FLASK_SECRET_KEY"] = generate()
    return "generated"
