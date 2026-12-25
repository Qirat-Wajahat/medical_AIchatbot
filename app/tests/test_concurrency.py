"""PDC tests: concurrent users, session consistency, Groq resilience, worker config, startup."""

import html
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from flask import Flask

from app import main as app_flask
from app.server import worker_config
from app.main import app
from app.ai import groq_responder


# The app chooses the follow-up question itself (and appends it when Groq's
# wording has none), so the mocked Groq reply is an acknowledgement only.
SAFE_GROQ_REPLY = "Thanks for sharing that."
_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _groq_ok_response(message=SAFE_GROQ_REPLY):
    return BytesIO(json.dumps({
        "choices": [{"message": {"content": json.dumps({"message": message})}}]
    }).encode("utf-8"))


def _last_bot_text(response):
    return html.unescape(response.get_json()["messages"][-1]["text"])


class _AppTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.secret_key = "test-secret"
        self._env = patch.dict(os.environ, {"GROQ_LLM_ENABLED": "0"})
        self._env.start()
        groq_responder.guard.reset()

    def tearDown(self):
        self._env.stop()
        groq_responder.guard.reset()


class MultipleUsersTests(_AppTestCase):
    def test_greeting_normal_and_medicine_turns(self):
        with app.test_client() as client:
            greeting = _last_bot_text(client.post("/chat", json={"message": "hi"}))
            self.assertIn("Hello", greeting)
            normal = _last_bot_text(client.post("/chat", json={"message": "I have a cough and runny nose"}))
            self.assertIn("cough", normal.lower())
            medicine = _last_bot_text(client.post("/chat", json={"message": "Which medicine should I take?"}))
            self.assertTrue("catalogue" in medicine.lower() or "medicine" in medicine.lower())

    def test_independent_users_in_parallel_threads_keep_separate_histories(self):
        symptoms = ["cough", "fever", "headache", "rash", "diarrhea", "sore throat", "nausea", "back pain"]

        def user(index):
            symptom = symptoms[index % len(symptoms)]
            marker = f"user{index}"
            with app.test_client() as client:
                client.post("/chat", json={"message": f"My name tag is {marker}. I have {symptom}"})
                client.post("/chat", json={"message": "It started yesterday"})
                with client.session_transaction() as sess:
                    history = [m["text"] for m in sess["chat_history"] if m["role"] == "user"]
            return marker, history

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(user, range(32)))

        for marker, history in results:
            self.assertEqual(len(history), 2)
            self.assertIn(marker, history[0])
            others = [m for m, _ in results if m != marker]
            joined = " ".join(history)
            for other in others:
                self.assertNotIn(other + ".", joined)

    def test_concurrent_requests_overlap_while_waiting_for_groq(self):
        """Threads overlap I/O waits: 8 requests each waiting 0.4s finish far below 8 x 0.4s."""
        def slow_groq(*_args, **_kwargs):
            time.sleep(0.4)
            return _groq_ok_response()

        def one_request(_):
            with app.test_client() as client:
                return client.post("/chat", json={"message": "I have a cough and runny nose"})

        with patch.dict(os.environ, {"GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real",
                                     "GROQ_MAX_CONCURRENCY": "8"}):
            with patch("app.ai.groq_responder.urlopen", side_effect=slow_groq):
                started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=8) as pool:
                    responses = list(pool.map(one_request, range(8)))
                elapsed = time.perf_counter() - started

        self.assertTrue(all(r.status_code == 200 for r in responses))
        self.assertTrue(all(SAFE_GROQ_REPLY in _last_bot_text(r) for r in responses))
        self.assertLess(elapsed, 8 * 0.4 * 0.5)


class SameSessionConsistencyTests(_AppTestCase):
    def test_serialized_turns_preserve_history_and_symptom_context(self):
        # This is what the browser now does: one in-flight /chat per session.
        with app.test_client() as client:
            for message in ["I have a cough", "I also have a fever", "It started two days ago"]:
                self.assertEqual(client.post("/chat", json={"message": message}).status_code, 200)
            with client.session_transaction() as sess:
                users = [m["text"] for m in sess["chat_history"] if m["role"] == "user"]
                context = sess["symptom_context"]
        self.assertEqual(users, ["I have a cough", "I also have a fever", "It started two days ago"])
        self.assertIn("cough", context["confirmed_symptoms"])
        self.assertIn("fever", context["confirmed_symptoms"])

    def test_overlapping_requests_from_one_cookie_are_isolated_and_last_write_wins(self):
        """Documents why the client must serialise: the server cannot merge them.

        Two requests carrying the same cookie each produce a complete, internally
        consistent turn (no crash, no cross-contamination), but each response
        cookie is derived only from its own request - whichever the browser stores
        last wins. The frontend lock prevents this situation.
        """
        with app.test_client() as seed:
            seed.post("/chat", json={"message": "I have a cough"})
            cookie = seed.get_cookie("session").value

        barrier = threading.Barrier(2)

        def overlapping(message):
            with app.test_client() as client:
                client.set_cookie("session", cookie)
                barrier.wait()
                client.post("/chat", json={"message": message})
                with client.session_transaction() as sess:
                    return [m["text"] for m in sess["chat_history"] if m["role"] == "user"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(overlapping, ["I also have a fever", "It started yesterday"])

        self.assertEqual(first, ["I have a cough", "I also have a fever"])
        self.assertEqual(second, ["I have a cough", "It started yesterday"])

    def test_frontend_serialises_chat_submissions(self):
        with app.test_client() as client:
            page = client.get("/").get_data(as_text=True)
        self.assertIn("navigator.locks", page)
        self.assertIn("sendChain = sendChain.then", page)

    def test_session_cookie_is_valid_on_any_worker_sharing_the_key(self):
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have a cough"})
            cookie = client.get_cookie("session").value

        def decode(secret):
            other_worker = Flask("other_worker")
            other_worker.secret_key = secret
            serializer = app.session_interface.get_signing_serializer(other_worker)
            return serializer.loads(cookie)

        self.assertIn("chat_history", decode("test-secret"))
        with self.assertRaises(Exception):
            decode("a-different-per-worker-key")

    def test_failed_turn_does_not_persist_partial_session(self):
        with app.test_client() as client:
            client.post("/chat", json={"message": "I have a cough"})
            before = client.get_cookie("session").value
            with patch("app.main.analyze_symptoms", side_effect=RuntimeError("boom")):
                response = client.post("/chat", json={"message": "I also have a fever"})
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.get_json(), {"ok": False, "error": "internal_error"})
            self.assertNotIn("Set-Cookie", response.headers)
            self.assertEqual(client.get_cookie("session").value, before)

    def test_healthz_reports_worker_pid(self):
        with app.test_client() as client:
            body = client.get("/healthz").get_json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["worker_pid"], os.getpid())


class GroqResilienceTests(_AppTestCase):
    def setUp(self):
        super().setUp()
        self._groq_env = patch.dict(os.environ, {
            "GROQ_FALLBACK_MODELS": "",   # one model: these tests cover the breaker itself
            "GROQ_LLM_ENABLED": "1", "GROQ_API_KEY": "test-key-not-real",
            "GROQ_BREAKER_THRESHOLD": "3", "GROQ_BREAKER_COOLDOWN_SECONDS": "30",
        })
        self._groq_env.start()

    def tearDown(self):
        self._groq_env.stop()
        super().tearDown()

    def _call(self):
        return groq_responder.generate_conversational_response(
            [{"role": "user", "text": "I have a cough"}], {"confirmed_symptoms": ["cough"]}
        )

    def test_timeout_falls_back_and_is_counted(self):
        with patch("app.ai.groq_responder.urlopen", side_effect=TimeoutError()):
            self.assertEqual(self._call(), "")
        stats = groq_responder.get_stats()
        self.assertEqual((stats["failures"], stats["timeouts"]), (1, 1))
        self.assertIsNotNone(groq_responder.last_call_seconds())

    def test_breaker_opens_after_consecutive_failures_and_skips_network(self):
        with patch("app.ai.groq_responder.urlopen", side_effect=OSError("down")) as urlopen:
            for _ in range(5):
                self.assertEqual(self._call(), "")
        self.assertEqual(urlopen.call_count, 3)
        stats = groq_responder.get_stats()
        self.assertTrue(stats["breaker_open"])
        self.assertEqual(stats["skipped_breaker_open"], 2)

    def test_success_resets_failure_count(self):
        with patch("app.ai.groq_responder.urlopen", side_effect=OSError("down")):
            self._call()
            self._call()
        with patch("app.ai.groq_responder.urlopen", return_value=_groq_ok_response()):
            self.assertEqual(self._call(), SAFE_GROQ_REPLY)
        self.assertEqual(groq_responder.get_stats()["consecutive_failures"], 0)

    def test_rate_limit_opens_breaker_immediately_without_retry(self):
        error = HTTPError(groq_responder.GROQ_CHAT_URL, 429, "Too Many Requests", {"Retry-After": "12"}, None)
        with patch("app.ai.groq_responder.urlopen", side_effect=error) as urlopen:
            self.assertEqual(self._call(), "")
            self.assertEqual(self._call(), "")
        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(groq_responder.get_stats()["rate_limited"], 1)

    def test_malformed_response_falls_back(self):
        with patch("app.ai.groq_responder.urlopen", return_value=BytesIO(b"not json")):
            self.assertEqual(self._call(), "")

    def test_concurrency_limit_rejects_excess_calls_instead_of_queueing_forever(self):
        release = threading.Event()

        def blocking(*_args, **_kwargs):
            release.wait(5)
            return _groq_ok_response()

        with patch.dict(os.environ, {"GROQ_MAX_CONCURRENCY": "2", "GROQ_QUEUE_WAIT_SECONDS": "0.2"}):
            with patch("app.ai.groq_responder.urlopen", side_effect=blocking) as urlopen:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(self._call) for _ in range(4)]
                    time.sleep(0.6)
                    release.set()
                    results = [f.result() for f in futures]
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(sorted(results), ["", "", SAFE_GROQ_REPLY, SAFE_GROQ_REPLY])
        self.assertEqual(groq_responder.get_stats()["rejected_busy"], 2)

    def test_chat_route_survives_groq_failure_with_local_reply(self):
        with patch("app.ai.groq_responder.urlopen", side_effect=OSError("down")):
            with app.test_client() as client:
                response = client.post("/chat", json={"message": "I have a cough and runny nose"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("cough", _last_bot_text(response).lower())

    def test_api_url_override_only_allows_https_or_loopback(self):
        cases = {
            "http://127.0.0.1:9100/v1/chat": "http://127.0.0.1:9100/v1/chat",
            "https://example.test/v1/chat": "https://example.test/v1/chat",
            "http://example.test/v1/chat": groq_responder.GROQ_CHAT_URL,
        }
        for value, expected in cases.items():
            with patch.dict(os.environ, {"GROQ_API_URL": value}):
                self.assertEqual(groq_responder._chat_url(), expected)


class WorkerConfigTests(unittest.TestCase):
    def test_defaults_follow_cpu_count_not_a_hardcoded_number(self):
        self.assertEqual(worker_config.build_settings({}, cpu_count=4)["workers"], 4)
        self.assertEqual(worker_config.build_settings({}, cpu_count=2)["workers"], 2)
        self.assertEqual(worker_config.build_settings({}, cpu_count=64)["workers"], worker_config.MAX_WORKERS)

    def test_threads_select_gthread_and_are_bounded(self):
        settings = worker_config.build_settings({"ANNA_WORKERS": "2", "ANNA_THREADS": "8"}, cpu_count=4)
        self.assertEqual((settings["worker_class"], settings["total_concurrency"]), ("gthread", 16))
        with self.assertRaises(ValueError):
            worker_config.build_settings({"ANNA_THREADS": "1000"}, cpu_count=4)
        with self.assertRaises(ValueError):
            worker_config.build_settings({"ANNA_THREADS": "4", "ANNA_WORKER_CLASS": "sync"}, cpu_count=4)
        with self.assertRaises(ValueError):
            worker_config.build_settings({"ANNA_WORKERS": "0"}, cpu_count=4)

    def test_worker_timeout_always_exceeds_groq_timeout(self):
        settings = worker_config.build_settings(
            {"ANNA_WORKER_TIMEOUT": "10", "GROQ_TIMEOUT_SECONDS": "30"}, cpu_count=1
        )
        self.assertGreater(settings["timeout"], 30)

    def test_shared_secret_key_is_generated_once_or_required(self):
        env = {}
        self.assertEqual(worker_config.ensure_shared_secret_key(env, generate=lambda: "k1"), "generated")
        self.assertEqual(env["FLASK_SECRET_KEY"], "k1")
        self.assertEqual(worker_config.ensure_shared_secret_key(env, generate=lambda: "k2"), "configured")
        self.assertEqual(env["FLASK_SECRET_KEY"], "k1")
        with self.assertRaises(RuntimeError):
            worker_config.ensure_shared_secret_key({"ANNA_REQUIRE_SECRET_KEY": "1"})

    def test_gunicorn_conf_exposes_expected_settings(self):
        code = (
            "import runpy, json; ns = runpy.run_path('app/server/gunicorn_conf.py'); "
            "print(json.dumps({k: ns[k] for k in ['workers','threads','worker_class','timeout','wsgi_app']}))"
        )
        env = dict(os.environ, ANNA_WORKERS="3", ANNA_THREADS="4", FLASK_SECRET_KEY="x")
        out = subprocess.run([sys.executable, "-c", code], cwd=_HERE, env=env,
                             capture_output=True, text=True, check=True)
        settings = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(settings, {"workers": 3, "threads": 4, "worker_class": "gthread",
                                    "timeout": 60, "wsgi_app": "app.wsgi:application"})


class StartupTests(unittest.TestCase):
    def test_import_does_not_load_nltk_or_scenarios(self):
        code = (
            "import sys; from app import main as app_flask; "
            "print('nltk' in sys.modules, 'preprocessor' in app_flask._LAZY_RESOURCES)"
        )
        env = dict(os.environ, GROQ_LLM_ENABLED="0")
        out = subprocess.run([sys.executable, "-c", code], cwd=_HERE, env=env,
                             capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False False")

    def test_lazy_resource_is_created_once_under_concurrency(self):
        app_flask._LAZY_RESOURCES.pop("preprocessor", None)
        self.addCleanup(app_flask._LAZY_RESOURCES.pop, "preprocessor", None)
        with patch.dict(app_flask._LAZY_FACTORIES, {"preprocessor": object}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                instances = list(pool.map(lambda _: app_flask.get_preprocessor(), range(16)))
        self.assertEqual(len({id(item) for item in instances}), 1)


if __name__ == "__main__":
    unittest.main()
