"""Any OpenAI-compatible API (``LLM_PROVIDER=openai_compat``, ``groq`` or ``mistral``; ``openai`` is an alias
for ``openai_compat``): OpenAI itself, Groq, Mistral, vLLM, LM Studio, Ollama's ``/v1``...

Mirrors :mod:`knowledge_forge.ollama`: ``generate``, ``generate_stream`` and ``embed``, over plain HTTP
(``/chat/completions`` and ``/embeddings`` under ``OPENAI_BASE_URL``). The API key is optional for a custom
(e.g. local) server and is only ever sent as a bearer header: it never appears in URLs, error messages or logs.
Neither does the server's response body.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from urllib.parse import urlsplit

import requests

from knowledge_forge.config import get_settings
from knowledge_forge.errors import ConfigurationError, LLMError, RateLimitError

logger = logging.getLogger(__name__)

TEXT_ONLY_MESSAGE = (
    "Audio, video and image sources need Gemini. OpenAI-compatible models take text only here; "
    "set GEMINI_API_KEY to read these files with Gemini."
)
UNEXPECTED_MESSAGE = "The model server returned a response in an unexpected format."


class _JSONValidateFailed(LLMError):
    """Groq answers HTTP 400 ``json_validate_failed`` when the model's JSON-mode output doesn't parse."""


def _url(path: str) -> str:
    return get_settings().openai_base_url.rstrip("/") + path


def _server() -> str:
    """The base URL without any ``user:password@`` part, safe to show in messages."""
    try:
        parts = urlsplit(get_settings().openai_base_url)
        host = f"{parts.hostname}:{parts.port}" if parts.port else (parts.hostname or "")
    except ValueError:
        return "OPENAI_BASE_URL"
    return f"{parts.scheme}://{host}{parts.path}" if parts.scheme and host else "OPENAI_BASE_URL"


def _headers() -> dict:
    key = get_settings().openai_api_key
    return {"Authorization": f"Bearer {key}"} if key else {}


def _post(path: str, payload: dict, stream: bool = False) -> requests.Response:
    # ``from None`` everywhere: the requests exception would carry the full URL into tracebacks.
    settings = get_settings()
    try:
        resp = requests.post(_url(path), json=payload, headers=_headers(), stream=stream,
                             timeout=settings.gemini_timeout_seconds)
    except (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema, requests.exceptions.InvalidSchema):
        raise ConfigurationError("OPENAI_BASE_URL is not a usable URL (e.g. https://api.openai.com/v1).") from None
    except requests.exceptions.InvalidHeader:  # its message would contain the header value, i.e. the key
        raise ConfigurationError("OPENAI_API_KEY contains characters that can't be sent in a header.") from None
    except requests.ConnectionError:
        raise ConfigurationError(f"Can't reach the model server at {_server()}. Check OPENAI_BASE_URL.") from None
    except requests.Timeout:
        raise LLMError("The model server took too long to answer. Please try again.") from None
    except requests.RequestException:  # e.g. a body cut off mid-transfer or a bad encoding: transient, retried
        raise LLMError("The model server sent a broken or incomplete response. Please try again.") from None
    status = resp.status_code
    if status < 400:
        return resp
    json_failed = status == 400 and "response_format" in payload and "json_validate_failed" in _body(resp)
    resp.close()
    if json_failed:
        raise _JSONValidateFailed(f"The model server returned HTTP {status}.")
    if status in (401, 403):
        raise ConfigurationError(f"The model server refused the request (HTTP {status}). Check OPENAI_API_KEY.")
    if status == 404:
        raise ConfigurationError(
            f"The model server has no model '{payload.get('model', '')}' or no {path} endpoint. "
            "Check OPENAI_MODEL, OPENAI_EMBED_MODEL and OPENAI_BASE_URL."
        )
    if status == 429:
        raise RateLimitError("The model server's rate limit was reached. Wait a moment and try again.")
    raise LLMError(f"The model server returned HTTP {status}.")


def _body(resp: requests.Response) -> str:
    """The error body, only to look for known error codes: it is never shown or logged."""
    try:
        return resp.text or ""
    except Exception:  # noqa: BLE001 - a body we can't read has no error code in it
        return ""


def _json(resp: requests.Response) -> dict:
    try:
        data = resp.json()
    except ValueError:
        raise LLMError("The model server returned a response that was not JSON.") from None
    if not isinstance(data, dict):
        raise LLMError(UNEXPECTED_MESSAGE)
    if data.get("error"):  # some servers report failures in a 200 body
        raise LLMError("The model server returned an error.")
    return data


def _first_choice(data: dict) -> dict:
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def _content(part) -> str:
    """The text of a ``message`` or ``delta`` object, or "" (refusals, tool calls and odd shapes)."""
    text = part.get("content") if isinstance(part, dict) else None
    return text if isinstance(text, str) else ""


def _messages(contents, system: str | None) -> list[dict]:
    if not isinstance(contents, str):
        raise ConfigurationError(TEXT_ONLY_MESSAGE)
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": contents}]


def _chat_payload(contents, system: str | None) -> dict:
    settings = get_settings()
    payload: dict = {"model": settings.openai_model, "messages": _messages(contents, system),
                     "temperature": settings.llm_temperature}
    if settings.llm_max_output_tokens:
        payload["max_tokens"] = settings.llm_max_output_tokens
    if "gpt-oss" in settings.openai_model:  # reasoning models: keep reasoning short so the answer fits
        payload["reasoning_effort"] = "low"
    return payload


def generate(contents, system: str | None = None, json_mode: bool = False) -> str:
    payload = _chat_payload(contents, system)
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        resp = _post("/chat/completions", payload)
    except _JSONValidateFailed:
        # Ask again without JSON mode; callers parse JSON out of plain text as well.
        plain = {k: v for k, v in payload.items() if k != "response_format"}
        resp = _post("/chat/completions", plain)
    text = _content(_first_choice(_json(resp)).get("message")).strip()
    if not text:
        raise LLMError("The model returned an empty response.")
    return text


def generate_stream(contents, system: str | None = None) -> Iterator[str]:
    """Yield text deltas from a server-sent-events stream; the connection is always closed."""
    payload = _chat_payload(contents, system)
    payload["stream"] = True
    resp = _post("/chat/completions", payload, stream=True)
    with resp:
        try:
            for raw in resp.iter_lines():
                line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw or "").strip()
                if not line.startswith("data:"):
                    continue  # blank keep-alives, ": comments" and "event:" lines
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    part = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(part, dict):
                    continue
                if part.get("error"):
                    raise LLMError("The model stopped with an error.")
                text = _content(_first_choice(part).get("delta"))
                if text:
                    yield text
        except requests.RequestException:
            raise LLMError("The connection to the model server was lost. Please try again.") from None


def embed(texts: list[str], model: str) -> list[list[float]]:
    data = _json(_post("/embeddings", {"model": model, "input": texts}))
    items = data.get("data")
    if not isinstance(items, list):
        raise LLMError(UNEXPECTED_MESSAGE)
    try:
        # Rows carry an ``index``; don't assume the server returns them in order.
        rows = sorted(enumerate(items), key=lambda pair: pair[1].get("index", pair[0]))
        return [[float(x) for x in row["embedding"]] for _, row in rows]
    except (AttributeError, KeyError, TypeError, ValueError):
        raise LLMError(UNEXPECTED_MESSAGE) from None
