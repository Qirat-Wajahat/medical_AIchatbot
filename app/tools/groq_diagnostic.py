"""Run safe, minimal Groq connectivity checks without sending patient data."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
MODEL = "openai/gpt-oss-120b"
MODELS_URL = "https://api.groq.com/openai/v1/models"
CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
SAFE_HEADERS = (
    "content-type", "date", "x-request-id", "request-id", "cf-ray", "server", "via",
    "retry-after", "x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
)


def _redact(body: str, api_key: str) -> str:
    if api_key:
        body = body.replace(api_key, "[REDACTED]")
    body = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[REDACTED]", body)
    body = re.sub(r"\bgsk_[A-Za-z0-9_-]{12,}\b", "[REDACTED]", body)
    body = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", body)
    return body


def _error_fields(body: str) -> dict:
    try:
        parsed = json.loads(body)
    except ValueError:
        return {}
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return error if isinstance(error, dict) else {}


def _probe(name: str, method: str, url: str, api_key: str, model: str, payload=None) -> dict:
    timestamp = datetime.now(timezone.utc).isoformat()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "AnnaBalla/1.0 (Groq API client; Python urllib)",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(url, data=data, headers=headers, method=method)
    result = {
        "check": name,
        "timestamp_utc": timestamp,
        "endpoint": url,
        "method": method,
        "model": model if payload is not None else None,
    }
    try:
        with urlopen(request, timeout=15) as response:
            body = response.read().decode("utf-8", errors="replace")
            result["status"] = getattr(response, "status", 200)
            response_headers = getattr(response, "headers", {})
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        result["status"] = error.code
        result["error_type"] = type(error).__name__
        response_headers = error.headers
        result["groq_error"] = {
            key: value
            for key, value in _error_fields(body).items()
            if key in {"message", "type", "code"}
        }
        error.close()
    except (URLError, TimeoutError, OSError) as error:
        result["status"] = None
        result["error_type"] = type(error).__name__
        result["error"] = _redact(str(error), api_key)
        print(json.dumps(result, ensure_ascii=False))
        return result

    result["request_id"] = (
        response_headers.get("x-request-id")
        or response_headers.get("request-id")
        or response_headers.get("cf-ray")
    )
    result["response_headers"] = {
        header: response_headers.get(header)
        for header in SAFE_HEADERS
        if response_headers.get(header)
    }
    result["response_body"] = _redact(body, api_key)
    if name == "models_list" and result["status"] == 200:
        try:
            ids = {item.get("id") for item in json.loads(body).get("data", []) if isinstance(item, dict)}
            result["configured_model_available"] = model in ids
        except (ValueError, AttributeError, TypeError):
            result["configured_model_available"] = False
        result.pop("response_body", None)
    if name == "minimal_chat" and result["status"] == 200:
        try:
            result["assistant_content"] = json.loads(body)["choices"][0]["message"].get("content")
            result["response_json_valid"] = True
        except (ValueError, KeyError, IndexError, TypeError):
            result["response_json_valid"] = False
        result.pop("response_body", None)
    print(json.dumps(result, ensure_ascii=False))
    return result


def main() -> int:
    inherited_key = os.environ.get("GROQ_API_KEY", "")
    env_file = ROOT / ".env"
    dotenv_key = (dotenv_values(env_file).get("GROQ_API_KEY") or "") if env_file.is_file() else ""
    from dotenv import load_dotenv

    load_dotenv(env_file)
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if inherited_key:
        key_source = "process environment"
    elif dotenv_key and api_key == dotenv_key:
        key_source = "repository .env"
    else:
        key_source = "missing or another source"
    configured_model = os.getenv("GROQ_MODEL", MODEL).strip()
    print(json.dumps({
        "check": "configuration",
        "api_key_loaded": bool(api_key),
        "api_key_source": key_source,
        "api_key_length": len(api_key),
        "api_key_has_expected_prefix": api_key.startswith("gsk_"),
        "api_key_has_whitespace": bool(api_key and api_key != api_key.strip()),
        "model": configured_model,
        "secret_values_printed": False,
    }))
    if not api_key:
        print(json.dumps({"check": "skipped", "reason": "No Groq API key is loaded."}))
        return 2

    models_result = _probe("models_list", "GET", MODELS_URL, api_key, configured_model)
    chat_result = _probe(
        "minimal_chat",
        "POST",
        CHAT_URL,
        api_key,
        configured_model,
        {
            "model": configured_model,
            "messages": [
                {"role": "system", "content": "Return one JSON object with boolean field ok set to true."},
                {"role": "user", "content": "Output the requested JSON now."},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": 400,
        },
    )
    return 0 if models_result.get("status") == 200 and chat_result.get("status") == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
