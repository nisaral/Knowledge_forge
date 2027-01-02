"""The OpenAI-compatible providers (``openai_compat``, ``groq``, ``mistral``), against a mocked HTTP API: no network."""
import json
import logging

import pytest
import requests
from fastapi.testclient import TestClient

from knowledge_forge import config, embeddings, gemini, ingestion, llm, logging_setup, openai_compat, studio, web
from knowledge_forge.errors import ConfigurationError, LLMError, RateLimitError
from tests.test_hardening import _events

KEY = "sk-test-secret-key-123456"
BASE = "https://api.example.test/v1"


class FakeResp:
    def __init__(self, body=None, status=200, lines=None, bad_json=False, broken_after=None, text=""):
        self.status_code = status
        self.text = text
        self._body = body
        self._lines = lines or []
        self._bad_json = bad_json
        self._broken_after = broken_after
        self.closed = False

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._body

    def iter_lines(self):
        for i, line in enumerate(self._lines):
            if self._broken_after is not None and i >= self._broken_after:
                raise requests.exceptions.ChunkedEncodingError("connection broken")
            yield line

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
        return False


def sse(*parts) -> list[bytes]:
    return [f"data: {json.dumps(p) if isinstance(p, dict) else p}".encode() for p in parts]


def delta(text) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def reply(text) -> dict:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]}


@pytest.fixture
def openai_env(monkeypatch):
    """LLM_PROVIDER=openai_compat with a key and an embedding model. GEMINI_API_KEY stays set (from conftest)
    to prove generation and embeddings don't use it."""
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.setenv("OPENAI_BASE_URL", BASE + "/")  # trailing slash must not double up
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_MODEL", "chat-model")
    monkeypatch.setenv("OPENAI_EMBED_MODEL", "embed-model")
    monkeypatch.delenv("LLM_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.setattr(gemini.time, "sleep", lambda _s: None)
    config.get_settings.cache_clear()


@pytest.fixture
def server(openai_env, monkeypatch):
    """A well-behaved fake server. Returns the list of (url, json, headers, stream) calls."""
    calls = []

    def post(url, json=None, headers=None, stream=False, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers or {}, "stream": stream, "timeout": timeout})
        if url.endswith("/embeddings"):
            rows = [{"index": i, "embedding": [float(i + 1)] * 16} for i in range(len(json["input"]))]
            return FakeResp(body={"object": "list", "data": list(reversed(rows))})  # out of order on purpose
        if stream:
            return FakeResp(lines=sse({"choices": [{"delta": {"role": "assistant"}}]}, delta("Hel"), delta("lo"),
                                      "[DONE]"))
        return FakeResp(body=reply('{"ok": true}' if json.get("response_format") else "Hi there"))

    monkeypatch.setattr(openai_compat.requests, "post", post)
    return calls


def use(monkeypatch, *responses):
    """Make the fake server answer with ``responses`` in turn (an Exception is raised instead)."""
    calls = []
    queue = list(responses)

    def post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(openai_compat.requests, "post", post)
    return calls


# ── Configuration ───────────────────────────────────────────────────────────
def test_settings(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert s.llm_provider == "gemini" and s.model_configured and not s.openai_compat  # default unchanged

    monkeypatch.setenv("LLM_PROVIDER", "OpenAI")  # alias of openai_compat
    monkeypatch.delenv("GEMINI_API_KEY")
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert s.llm_provider == "openai_compat" and s.openai_compat and not s.local_models
    assert s.openai_base_url == "https://api.openai.com/v1" and s.openai_model == "gpt-4o-mini"
    assert s.openai_embed_model == "" and not s.openai_embeddings
    assert not s.model_configured  # OpenAI's own API needs a key

    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1/")
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert s.openai_base_url == "http://localhost:8080/v1" and s.model_configured  # keyless local server

    monkeypatch.setenv("OPENAI_EMBED_MODEL", "embed-model")
    config.get_settings.cache_clear()
    assert config.get_settings().openai_embeddings


@pytest.mark.parametrize("provider, key_var, base, model", [
    ("groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    ("mistral", "MISTRAL_API_KEY", "https://api.mistral.ai/v1", "mistral-small-latest"),
])
def test_groq_and_mistral_presets(monkeypatch, provider, key_var, base, model):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1")
    config.get_settings.cache_clear()
    assert not config.get_settings().model_configured  # a key is always required, even with a custom URL

    monkeypatch.delenv("OPENAI_BASE_URL")
    monkeypatch.setenv(key_var, KEY)
    config.get_settings.cache_clear()
    s = config.get_settings()
    assert (s.openai_base_url, s.openai_model, s.openai_api_key) == (base, model, KEY) and s.model_configured

    monkeypatch.setenv("OPENAI_API_KEY", "sk-wins")
    config.get_settings.cache_clear()
    assert config.get_settings().openai_api_key == "sk-wins"

    calls = use(monkeypatch, FakeResp(body=reply("ok")))
    monkeypatch.setattr(gemini, "generate", lambda *a, **k: pytest.fail("Gemini called"))
    assert llm.generate_content("hi") == "ok"
    assert calls[0]["url"] == base + "/chat/completions"
    assert calls[0]["headers"] == {"Authorization": "Bearer sk-wins"}


def test_missing_key_says_what_to_set(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compat")
    monkeypatch.delenv("GEMINI_API_KEY")
    config.get_settings.cache_clear()
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY") as info:
        llm.generate_content("hi")
    assert "OPENAI_BASE_URL" in str(info.value) and "GEMINI_API_KEY is not set" not in str(info.value)


def test_gemini_stays_the_default(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    config.get_settings.cache_clear()
    monkeypatch.setattr(gemini, "generate", lambda prompt, **_k: "from gemini")
    monkeypatch.setattr(openai_compat.requests, "post", lambda *a, **k: pytest.fail("OpenAI API called"))
    assert llm.generate_content("hi") == "from gemini"


# ── Generation ──────────────────────────────────────────────────────────────
def test_generation_request_and_json_mode(server, monkeypatch):
    assert llm.generate_content("hi", system="be brief") == "Hi there"
    call = server[-1]
    assert call["url"] == BASE + "/chat/completions"
    assert call["headers"] == {"Authorization": f"Bearer {KEY}"}
    body = call["json"]
    assert body["model"] == "chat-model" and body["temperature"] == 0.3
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    assert "response_format" not in body and "max_tokens" not in body and "stream" not in body
    assert "reasoning_effort" not in body

    assert llm.generate_content("hi", json_mode=True) == '{"ok": true}'
    assert server[-1]["json"]["response_format"] == {"type": "json_object"}

    monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "256")
    config.get_settings.cache_clear()
    llm.generate_content("hi")
    assert server[-1]["json"]["max_tokens"] == 256


def test_api_key_is_optional_for_a_custom_server(server, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("GEMINI_API_KEY")  # configured by the custom OPENAI_BASE_URL alone
    config.get_settings.cache_clear()
    assert llm.generate_content("hi") == "Hi there"
    assert "Authorization" not in server[-1]["headers"]


def test_studio_uses_openai_model(server):
    assert studio.generate_content("x") == "Hi there"


def test_gpt_oss_models_get_low_reasoning_effort(server, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "openai/gpt-oss-20b")
    config.get_settings.cache_clear()
    llm.generate_content("hi")
    list(llm.stream_content("hi"))
    assert [c["json"]["reasoning_effort"] for c in server] == ["low", "low"]


def test_groq_json_validate_failed_is_retried_without_json_mode(openai_env, monkeypatch):
    failed = FakeResp(status=400, text=f'{{"error": {{"code": "json_validate_failed", "failed_generation": "{KEY}"}}}}')
    calls = use(monkeypatch, failed, FakeResp(body=reply('Here: {"ok": true}')))
    assert llm.generate_content("hi", json_mode=True) == 'Here: {"ok": true}'
    assert len(calls) == 2 and failed.closed
    assert calls[0]["json"]["response_format"] == {"type": "json_object"} and "response_format" not in calls[1]["json"]

    # Other 400s, and 400s outside JSON mode, are plain errors that never echo the body.
    for json_mode, text in ((True, f"bad request {KEY}"), (False, "json_validate_failed")):
        calls = use(monkeypatch, FakeResp(status=400, text=text))
        with pytest.raises(LLMError, match="HTTP 400") as info:
            llm.generate_content("hi", json_mode=json_mode)
        assert KEY not in str(info.value) and "json_validate_failed" not in str(info.value)
        assert all("response_format" in c["json"] for c in calls) == json_mode


# ── Streaming ───────────────────────────────────────────────────────────────
def test_streaming_parses_sse_and_closes(openai_env, monkeypatch):
    lines = [b"", b": keep-alive", b"event: message", *sse({"choices": []}, "{not json", delta(None)),
             *sse(delta("Hel"), delta(""), delta("lo"), "[DONE]", delta("after done"))]
    resp = FakeResp(lines=lines)
    calls = use(monkeypatch, resp)
    assert "".join(llm.stream_content("hi")) == "Hello"
    assert calls[0]["stream"] is True and calls[0]["json"]["stream"] is True
    assert resp.closed


def test_stream_closed_when_consumer_stops_early(openai_env, monkeypatch):
    resp = FakeResp(lines=sse(delta("a"), delta("b"), "[DONE]"))
    use(monkeypatch, resp)
    stream = llm.stream_content("hi")
    assert next(stream) == "a"
    stream.close()  # e.g. the browser hung up
    assert resp.closed


def test_stream_errors(openai_env, monkeypatch):
    resp = FakeResp(lines=sse(delta("a"), {"error": {"message": f"boom {KEY}"}}))
    use(monkeypatch, resp)
    with pytest.raises(LLMError, match="stopped with an error") as info:
        list(llm.stream_content("hi"))
    assert KEY not in str(info.value) and resp.closed

    resp = FakeResp(lines=sse(delta("a"), delta("b")), broken_after=1)
    use(monkeypatch, resp)
    with pytest.raises(LLMError, match="connection to the model server was lost"):
        list(llm.stream_content("hi"))
    assert resp.closed

    resp = FakeResp(status=503)
    use(monkeypatch, resp)
    with pytest.raises(LLMError, match="HTTP 503"):
        list(llm.stream_content("hi"))
    assert resp.closed

    resp = FakeResp(status=429)
    calls = use(monkeypatch, resp)
    with pytest.raises(RateLimitError):
        list(llm.stream_content("hi"))
    assert len(calls) == 1 and resp.closed


# ── Embeddings ──────────────────────────────────────────────────────────────
def test_embeddings_keep_input_order(server, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")  # OPENAI_EMBED_MODEL alone enables dense retrieval
    config.get_settings.cache_clear()
    vecs = embeddings.gemini_embed(["first", "second"])
    assert vecs.shape == (2, 16) and vecs[0][0] == 1.0 and vecs[1][0] == 2.0
    sent = [c for c in server if c["url"].endswith("/embeddings")]
    assert sent[-1]["url"] == BASE + "/embeddings"
    assert sent[-1]["json"] == {"model": "embed-model", "input": ["first", "second"]}
    assert sent[-1]["headers"] == {"Authorization": f"Bearer {KEY}"}
    assert embeddings.gemini_embed_query("what").shape == (16,)


def test_without_embed_model_embeddings_follow_gemini_or_bm25(openai_env, monkeypatch):
    """No OPENAI_EMBED_MODEL: Gemini embeds when its key is set, otherwise zero-key mode (BM25 only)."""
    monkeypatch.delenv("OPENAI_EMBED_MODEL")
    config.get_settings.cache_clear()
    monkeypatch.setattr(openai_compat.requests, "post", lambda *a, **k: pytest.fail("OpenAI /embeddings called"))
    sent = []
    monkeypatch.setattr(gemini, "embed", lambda texts, *a: sent.append(texts) or [[0.5] * 16 for _ in texts])
    assert embeddings.gemini_embed(["x"]).shape == (1, 16) and sent

    monkeypatch.delenv("GEMINI_API_KEY")
    config.get_settings.cache_clear()
    embeddings.reset_embedding_state()
    with pytest.raises(ConfigurationError, match="BM25"):
        embeddings.gemini_embed(["x"])


def test_embedding_dimension_mismatch_is_explained(openai_env, monkeypatch):
    use(monkeypatch, FakeResp(body={"data": [{"index": 0, "embedding": [0.1] * 1536}]}))
    with pytest.raises(ConfigurationError, match="EMBED_DIM=1536"):
        embeddings.gemini_embed(["x"])


@pytest.mark.parametrize("body", [
    {"data": "nope"},
    {"data": [{"index": 0}]},
    {"data": [{"index": 0, "embedding": ["a", "b"]}]},
    {"data": ["not an object"]},
    {"error": {"message": "bad"}},
    ["a", "list"],
])
def test_malformed_embeddings(openai_env, monkeypatch, body):
    use(monkeypatch, FakeResp(body=body))
    with pytest.raises(LLMError):
        openai_compat.embed(["x"], "embed-model")


# ── Errors ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("status, error, match", [
    (401, ConfigurationError, "Check OPENAI_API_KEY"),
    (403, ConfigurationError, "Check OPENAI_API_KEY"),
    (404, ConfigurationError, "no model 'chat-model'"),
    (429, RateLimitError, "rate limit"),
])
def test_http_errors_are_actionable_and_not_retried(openai_env, monkeypatch, status, error, match):
    resp = FakeResp(status=status, body={"error": {"message": f"Incorrect API key provided: {KEY}"}})
    calls = use(monkeypatch, resp)
    with pytest.raises(error, match=match) as info:
        llm.generate_content("hi")
    assert len(calls) == 1 and resp.closed
    assert KEY not in str(info.value) and "Incorrect" not in str(info.value)


def test_server_errors_and_timeouts_are_retried(openai_env, monkeypatch):
    calls = use(monkeypatch, FakeResp(status=500), FakeResp(body=reply("recovered")))
    assert llm.generate_content("hi") == "recovered" and len(calls) == 2

    calls = use(monkeypatch, requests.exceptions.ReadTimeout("read timed out"))
    with pytest.raises(LLMError, match="took too long"):
        llm.generate_content("hi")
    assert len(calls) == config.get_settings().llm_max_retries


@pytest.mark.parametrize("resp", [
    FakeResp(bad_json=True),
    FakeResp(body={"choices": []}),
    FakeResp(body={"choices": "nope"}),
    FakeResp(body=reply(None)),
    FakeResp(body=reply("   ")),
    FakeResp(body={"choices": [{"message": {"content": [{"type": "text"}]}}]}),
    FakeResp(body={"error": {"message": "overloaded"}}),
])
def test_malformed_replies_raise_llm_error(openai_env, monkeypatch, resp):
    use(monkeypatch, resp)
    with pytest.raises(LLMError):
        llm.generate_content("hi")


def test_unreachable_server_hides_key_and_credentials(openai_env, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:pa55word@api.example.test:8443/v1")
    config.get_settings.cache_clear()
    use(monkeypatch, requests.exceptions.ConnectionError(f"refused; Authorization: Bearer {KEY}"))
    with pytest.raises(ConfigurationError, match="Check OPENAI_BASE_URL") as info:
        llm.generate_content("hi")
    message = str(info.value)
    assert "https://api.example.test:8443/v1" in message
    assert KEY not in message and "pa55word" not in message
    assert info.value.__cause__ is None and info.value.__suppress_context__


@pytest.mark.parametrize("exc, error, match, retried", [
    # Settings problems: fail at once with a message naming the setting.
    (requests.exceptions.InvalidURL("bad"), ConfigurationError, "OPENAI_BASE_URL is not a usable URL", False),
    (requests.exceptions.MissingSchema("no scheme"), ConfigurationError, "OPENAI_BASE_URL is not a usable URL", False),
    (requests.exceptions.InvalidSchema("ftp://"), ConfigurationError, "OPENAI_BASE_URL is not a usable URL", False),
    (requests.exceptions.InvalidHeader(f"bad header value: 'Bearer {KEY}\\n'"), ConfigurationError,
     "OPENAI_API_KEY contains", False),
    (requests.exceptions.ConnectionError("refused"), ConfigurationError, "Can't reach the model server", False),
    (requests.exceptions.ConnectTimeout("connect timed out"), ConfigurationError, "Can't reach the model server",
     False),
    # Transient failures while reading the answer: retried with backoff.
    (requests.exceptions.ReadTimeout("read timed out"), LLMError, "took too long", True),
    (requests.exceptions.ChunkedEncodingError("body cut off"), LLMError, "broken or incomplete", True),
    (requests.exceptions.ContentDecodingError("bad gzip"), LLMError, "broken or incomplete", True),
])
def test_transport_errors_are_classified(openai_env, monkeypatch, exc, error, match, retried):
    calls = use(monkeypatch, exc)
    with pytest.raises(error, match=match) as info:
        llm.generate_content("hi")
    assert len(calls) == (config.get_settings().llm_max_retries if retried else 1)
    assert KEY not in str(info.value) and info.value.__cause__ is None


def test_broken_response_recovers_on_retry(openai_env, monkeypatch):
    calls = use(monkeypatch, requests.exceptions.ChunkedEncodingError("body cut off"), FakeResp(body=reply("ok")))
    assert llm.generate_content("hi") == "ok" and len(calls) == 2

    row = FakeResp(body={"data": [{"index": 0, "embedding": [0.5] * 16}]})
    calls = use(monkeypatch, row, requests.exceptions.ChunkedEncodingError("body cut off"), row)
    assert embeddings.gemini_embed(["x"]).shape == (1, 16)
    assert len(calls) == 3  # model probe, broken batch, retried batch


def test_configured_timeout_is_used(server, monkeypatch):
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)
    config.get_settings.cache_clear()
    llm.generate_content("hi")
    assert server[-1]["timeout"] == 60
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "17")
    config.get_settings.cache_clear()
    server.clear()
    llm.generate_content("hi")
    list(llm.stream_content("hi"))
    embeddings.gemini_embed(["x"])
    assert len(server) == 4 and {c["timeout"] for c in server} == {17}  # chat, stream, probe, embed


def test_api_key_is_redacted_from_logs(openai_env, monkeypatch):
    seen = []

    class Recording(logging_setup.RedactingFilter):
        def __init__(self, secrets=None):
            super().__init__(secrets)
            seen.append(self)

    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    monkeypatch.setattr(logging_setup, "RedactingFilter", Recording)
    try:
        logging_setup.configure_logging(config.get_settings(), force=True)
    finally:
        root.handlers[:] = saved
        root.setLevel(level)
    assert KEY in seen[0].secrets
    assert KEY not in seen[0].redact(f"calling with Authorization: Bearer {KEY}")


# ── Files: Gemini only when GEMINI_API_KEY is set ───────────────────────────
def test_files_need_a_gemini_key(openai_env, monkeypatch):
    llm.ensure_gemini_configured()  # GEMINI_API_KEY is set: files go to Gemini (documented)
    monkeypatch.delenv("GEMINI_API_KEY")
    config.get_settings.cache_clear()
    monkeypatch.setattr(gemini, "upload_file", lambda *a: pytest.fail("sent to Gemini"))
    with pytest.raises(ConfigurationError, match="need Gemini"):
        llm.ensure_gemini_configured()
    with pytest.raises(ConfigurationError, match="need Gemini"):
        ingestion.ingest_file_via_gemini(b"\x89PNG", "image/png", "describe")
    with pytest.raises(ConfigurationError, match="need Gemini"):
        openai_compat.generate(["file", "prompt"])


# ── Web ─────────────────────────────────────────────────────────────────────
def test_status_endpoints_report_the_provider(openai_env, kb, monkeypatch):
    client = TestClient(web.create_app(kb))
    data = client.get("/api/get-sources").json()
    assert data["provider"] == "openai_compat" and data["gemini_configured"] is True
    ready = client.get("/api/ready").json()
    assert ready["provider"] == "openai_compat" and ready["gemini_configured"] is True

    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "GEMINI_API_KEY"):
        monkeypatch.delenv(name)
    config.get_settings.cache_clear()
    assert client.get("/api/get-sources").json()["gemini_configured"] is False


def test_chat_stream_endpoint_end_to_end(openai_env, kb, monkeypatch):
    """/api/chat/stream through llm.stream_content and openai_compat, with only the HTTP call faked."""
    kb.add_chunks(["photosynthesis converts light into sugar", "chlorophyll absorbs light"], "bio", "text")
    client = TestClient(web.create_app(kb))

    resp = FakeResp(lines=sse(delta("Sugar "), delta("[1]."), "[DONE]"))
    calls = use(monkeypatch, resp)
    r = client.post("/api/chat/stream", json={"message": "light?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert [e for e, _ in events] == ["meta", "token", "token", "done"]
    assert events[-1][1]["answer"] == "Sugar [1]." and events[-1][1]["grounded"]
    sent = calls[0]
    assert sent["url"] == BASE + "/chat/completions" and sent["stream"] is True and sent["json"]["stream"] is True
    assert sent["json"]["model"] == "chat-model" and sent["json"]["messages"][0]["role"] == "system"
    assert "light?" in sent["json"]["messages"][-1]["content"]
    assert resp.closed

    # A failure mid-stream ends with an error event (502), never the key or the server's text.
    resp = FakeResp(lines=sse(delta("partial"), {"error": {"message": f"upstream detail {KEY}"}}))
    use(monkeypatch, resp)
    r = client.post("/api/chat/stream", json={"message": "light?"})
    events = _events(r.text)
    assert events[-1][0] == "error" and events[-1][1]["status"] == 502
    assert KEY not in r.text and "upstream detail" not in r.text and resp.closed

    # A rejected key fails before any token, as a configuration error (503).
    use(monkeypatch, FakeResp(status=401))
    events = _events(client.post("/api/chat/stream", json={"message": "light?"}).text)
    assert events[-1][0] == "error" and events[-1][1]["status"] == 503 and "OPENAI_API_KEY" in events[-1][1]["message"]


def test_startup_warning_names_the_provider_settings(monkeypatch, caplog, kb):
    def warnings_on_startup() -> str:
        config.get_settings.cache_clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="knowledge_forge.web"):
            web.create_app(kb)
        return caplog.text

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GEMINI_API_KEY")
    text = warnings_on_startup()
    assert "GROQ_API_KEY" in text and "GEMINI_API_KEY is not set" not in text

    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert "GROQ_API_KEY" not in warnings_on_startup()  # configured: no warning

    monkeypatch.delenv("LLM_PROVIDER")
    assert "GEMINI_API_KEY is not set" in warnings_on_startup()  # Gemini's message is unchanged
