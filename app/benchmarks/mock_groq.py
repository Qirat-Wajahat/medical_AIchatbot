"""Local stand-in for the Groq chat-completions endpoint.

It waits a fixed, configurable time (simulating network + model latency) and
returns a fixed, safe reply in the Groq/OpenAI response shape. It never forwards
anything anywhere; the API key the app sends is ignored.

    python -m app.benchmarks.mock_groq --port 9100 --latency-ms 500

Point the app at it with:
    GROQ_API_URL=http://127.0.0.1:9100/openai/v1/chat/completions
    GROQ_API_KEY=bench-not-a-real-key   GROQ_LLM_ENABLED=1
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MOCK_REPLY = "Thanks for sharing that. How are you feeling right now?"


def make_handler(latency_seconds: float):
    body = json.dumps({
        "choices": [{"message": {"content": json.dumps({"message": MOCK_REPLY})}}]
    }).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 (http.server naming)
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            if latency_seconds > 0:
                time.sleep(latency_seconds)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - readiness probe
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    return Handler


class MockGroqServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 512


def start(port: int, latency_ms: float, host: str = "127.0.0.1"):
    """Start in a background thread; returns the server (call .shutdown())."""
    server = MockGroqServer((host, port), make_handler(latency_ms / 1000.0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main():
    parser = argparse.ArgumentParser(description="Mock Groq endpoint with simulated latency")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--latency-ms", type=float, default=500)
    args = parser.parse_args()
    server = MockGroqServer((args.host, args.port), make_handler(args.latency_ms / 1000.0))
    print(f"mock groq listening on http://{args.host}:{args.port} latency={args.latency_ms}ms", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
