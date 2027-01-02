"""FastAPI application factory and JSON API for KnowledgeForge.

Views are plain synchronous functions (the retrieval, embedding and Gemini clients all block),
so each request is parsed asynchronously, then its view runs in the thread pool with the parsed
body available through :func:`_req`. Interactive API docs are served at ``/docs``.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from knowledge_forge import __version__, anki_import, belief, exports, js_render, learning, studio
from knowledge_forge import create as create_mod
from knowledge_forge import graph as graph_mod
from knowledge_forge import ollama as ollama_mod
from knowledge_forge import packs as packs_mod
from knowledge_forge.cache import redis_health_check, try_rate_limit
from knowledge_forge.chunking import content_hash, normalize_text
from knowledge_forge.config import get_settings
from knowledge_forge.crawler import get_crawl_manager, store_text
from knowledge_forge.errors import (
    EmptyKnowledgeBase,
    IngestionError,
    KnowledgeForgeError,
    LLMError,
    NotFoundError,
    RateLimitError,
    ValidationError,
)
from knowledge_forge.ingestion import (
    SOURCE_TYPES,
    ingest_file_via_gemini,
    ingest_pdf_bytes,
    ingest_text_source,
    resolve_render_mode,
    safe_filename,
    sniff_file_type,
)
from knowledge_forge.knowledge_base import KnowledgeBase, get_knowledge_base
from knowledge_forge.llm import (
    clean_label,
    ensure_model_configured,
    generate_content,
    missing_model_message,
    normalize_mermaid,
    parse_json_output,
    stream_content,
    validate_flashcards,
    validate_quiz,
    validate_storyboard,
)
from knowledge_forge.logging_setup import configure_logging
from knowledge_forge.prompts import (
    FILE_PROMPTS,
    JSON_TOOLS,
    SYSTEM_INSTRUCTION,
    TOOL_ALIASES,
    TOOLS,
    answer_prompt,
    chat_prompt,
    cited_numbers,
    cluster_label_prompt,
    entities_prompt,
    repair_json_prompt,
    summary_prompt,
    tool_prompt,
)
from knowledge_forge.research import analysis as research_analysis
from knowledge_forge.research import arxiv as research_arxiv
from knowledge_forge.research import bundle as research_bundle
from knowledge_forge.research import extractors, workbench
from knowledge_forge.research import store as research_store
from knowledge_forge.search import search as search_kb

logger = logging.getLogger("knowledgeforge")

NO_CONTEXT_ANSWER = (
    "I couldn't find anything relevant in your knowledge base. Add a document, web page or "
    "video on this topic first, or try rephrasing the question."
)

_VALIDATORS = {
    "flashcards": (validate_flashcards, '[{"question": str, "answer": str}]'),
    "storyboard": (validate_storyboard, '[{"title": str, "scene": str}]'),
    "quiz": (validate_quiz, '[{"question": str, "options": [4 x str], "answer": int, "explanation": str}]'),
}


# ─── Request context ────────────────────────────────────────────────────────
@dataclass
class Upload:
    filename: str
    mimetype: str
    data: bytes

    def read(self, n: int = -1) -> bytes:
        return self.data if n < 0 else self.data[:n]


@dataclass
class RequestContext:
    """What a synchronous view needs from the request, read up front on the event loop."""
    json: object = None
    files: dict = field(default_factory=dict)
    remote_addr: str = "unknown"
    limiter: RateLimiter | None = None


_request_ctx: ContextVar[RequestContext] = ContextVar("kf_request")


def _req() -> RequestContext:
    return _request_ctx.get()


def jsonify(payload) -> JSONResponse:
    return JSONResponse(payload)


# ─── Helpers ────────────────────────────────────────────────────────────────
def _error(message: str, status: int):
    return jsonify({"success": False, "message": message}), status


def _json_body() -> dict:
    data = _req().json
    if not isinstance(data, dict):
        raise ValidationError("Invalid or missing JSON body.")
    return data


def _opt_str(data: dict, key: str, max_len: int | None = None) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError(f"'{key}' must be a string.")
    value = value.strip() or None
    if value and max_len and len(value) > max_len:
        raise ValidationError(f"'{key}' is too long (max {max_len} characters).")
    return value


def _required_str(data: dict, key: str, label: str, max_len: int | None = None) -> str:
    value = _opt_str(data, key)
    if not value:
        raise ValidationError(f"{label} is required.")
    if max_len and len(value) > max_len:
        raise ValidationError(f"{label} is too long (max {max_len} characters).")
    return value


def _citations(hits: list[dict], answer: str | None = None) -> list[dict]:
    """Numbered citations; ``cited`` marks the ones the answer actually references."""
    limit = get_settings().citation_snippet_chars
    used = cited_numbers(answer) if answer is not None else set()
    return [
        {
            "n": i,
            "source": h.get("source", ""),
            "source_type": h.get("source_type", "text"),
            "snippet": (h.get("text") or "")[:limit],
            "score": h.get("score"),
            "cited": i in used,
        }
        for i, h in enumerate(hits, start=1)
    ]


def _clean_history(raw, turns: int) -> list[dict]:
    """Validate client-supplied chat history and keep the last ``turns`` exchanges."""
    if not isinstance(raw, list) or turns <= 0:
        return []
    limit = get_settings().history_message_chars
    cleaned = []
    for item in raw[-turns * 2:]:
        if not isinstance(item, dict):
            continue
        role = "user" if item.get("role") == "user" else "assistant"
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content.strip()[:limit]})
    return cleaned


class RateLimiter:
    """Per-client sliding-window limiter for the expensive (LLM-backed) endpoints.

    Workers share a Redis window when configured, with a per-process fallback.
    """

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.per_minute <= 0:
            return
        message = "Too many requests. Please wait a minute and try again."
        allowed = try_rate_limit(key, self.per_minute)
        if allowed is not None:
            if not allowed:
                raise RateLimitError(message)
            return

        now = time.monotonic()
        with self._lock:
            window = self._hits[key]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.per_minute:
                raise RateLimitError(message)
            window.append(now)
            if len(self._hits) > 10_000:  # drop idle clients so memory stays bounded
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60]:
                    del self._hits[k]


def api_endpoint(fn=None, *, limited: bool = False):
    """Translate domain errors into consistent JSON responses (optionally rate limited)."""

    def decorate(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            try:
                ctx = _req()
                if limited and ctx.limiter is not None:
                    ctx.limiter.check(ctx.remote_addr or "unknown")
                return view(*args, **kwargs)
            except KnowledgeForgeError as exc:
                if exc.status >= 500:
                    logger.warning("%s failed: %s", view.__name__, exc)
                return _error(str(exc), exc.status)
            except Exception:
                logger.exception("%s failed unexpectedly", view.__name__)
                return _error("Something went wrong on the server. Please try again.", 500)

        return wrapper

    return decorate(fn) if fn is not None else decorate


def _scope(kb: KnowledgeBase, data: dict) -> str | None:
    """Return the requested source filter, or 404 if that source does not exist."""
    source = _opt_str(data, "source", get_settings().source_name_max_chars)
    if source and not kb.source_exists(source):
        raise NotFoundError("That source is no longer in your knowledge base. Pick another or clear the focus.")
    return source


def _note_label(text: str, title: str | None) -> str:
    if title:
        return title
    preview = normalize_text(text)[:48].strip()
    return f"Note: {preview} · {content_hash(normalize_text(text))[:6]}"


def _ingest(kb: KnowledgeBase, text: str | None, source: str, source_type: str, metadata=None):
    settings = get_settings()
    res = store_text(kb, text or "", source, source_type, metadata)
    added, removed, truncated = res["added"], res["removed"], res["truncated"]
    if added and removed:
        message = f"Updated {source_type} source: {added} new chunk{'s' if added != 1 else ''}, {removed} removed."
    elif added:
        message = f"Added {added} chunk{'s' if added != 1 else ''} from {source_type}."
    elif removed:
        message = f"Updated {source_type} source: removed {removed} outdated chunk{'s' if removed != 1 else ''}."
    else:
        message = "This content is already in your knowledge base; nothing new to add."
    if truncated:
        message += f" (Content was truncated to {settings.max_text_chars:,} characters.)"
    return jsonify({
        "success": True,
        "message": message,
        "chunks_added": added,
        "chunks_removed": removed,
        "chunks_total": res["total"],
        "source": source,
        "source_type": source_type,
    })


def _balanced_text(chunks: list[dict], budget: int) -> str:
    """Take chunks round-robin across sources (in document order) up to ``budget`` chars."""
    by_source: dict[str, list[str]] = {}
    for c in chunks:
        by_source.setdefault(c["source"], []).append(c["text"])
    queues = [deque(v) for v in by_source.values()]
    parts: list[str] = []
    used = 0
    while queues and used < budget:
        for q in list(queues):
            if not q:
                queues.remove(q)
                continue
            piece = q.popleft()[: budget - used]
            parts.append(piece)
            used += len(piece) + 1
            if used >= budget:
                break
    return "\n".join(parts)


def _structured(tool: str, prompt: str) -> list[dict]:
    """Generate JSON for ``tool`` and validate it, with one repair round-trip."""
    validate, shape = _VALIDATORS[tool]
    raw = generate_content(prompt, system=SYSTEM_INSTRUCTION, json_mode=True)
    try:
        items = validate(parse_json_output(raw))
    except LLMError:
        items = []
    if not items:
        logger.info("Structured %s output invalid; asking the model to repair it", tool)
        repaired = generate_content(repair_json_prompt(raw, shape), json_mode=True)
        try:
            items = validate(parse_json_output(repaired))
        except LLMError:
            items = []
    if not items:
        raise LLMError("The model returned an unexpected format. Please try again.")
    return items


def _opt_int(data: dict, key: str, default: int, lo: int, hi: int) -> int:
    value = data.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValidationError(f"'{key}' must be a number.")
    try:
        value = int(value)
    except ValueError as exc:
        raise ValidationError(f"'{key}' must be a number.") from exc
    if not lo <= value <= hi:
        raise ValidationError(f"'{key}' must be between {lo} and {hi}.")
    return value


def _opt_float(data: dict, key: str, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
    v = data.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValidationError(f"{key} must be a number.") from None
    return min(hi, max(lo, v))


def _opt_bool(data: dict, key: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValidationError(f"'{key}' must be true or false.")
    return value


def _str_list(data: dict, key: str, limit: int = 200) -> list[str] | None:
    value = data.get(key)
    if value in (None, "", []):
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and 0 < len(v) <= 2000 for v in value):
        raise ValidationError(f"'{key}' must be a list of strings.")
    return value[:limit]


def _studio_scope(kb: KnowledgeBase, data: dict) -> set[str] | None:
    """Scope from ``sources``/``groups`` (lists) or the legacy single ``source`` focus."""
    sources = _str_list(data, "sources") or []
    single = _opt_str(data, "source", get_settings().source_name_max_chars)
    if single:
        if not kb.source_exists(single):
            raise NotFoundError("That source is no longer in your knowledge base. Pick another or clear the focus.")
        sources.append(single)
    return studio.scope_sources(kb, sources or None, _str_list(data, "groups"))


def _need_content(kb: KnowledgeBase):
    if kb.count() == 0:
        raise EmptyKnowledgeBase()


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ─── Application factory ────────────────────────────────────────────────────
async def _read_request(request: Request, limiter, max_bytes: int) -> RequestContext:
    ctx = RequestContext(remote_addr=request.client.host if request.client else "unknown", limiter=limiter)
    if request.method not in ("POST", "PUT", "PATCH"):
        return ctx
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        form = await request.form(max_files=4, max_fields=50)
        for key, value in form.multi_items():
            if hasattr(value, "read") and getattr(value, "filename", None) is not None:
                data = await value.read(max_bytes + 1)
                ctx.files[key] = Upload(value.filename or "", value.content_type or "", data)
    elif "json" in ctype:
        try:
            ctx.json = json.loads(await request.body() or b"null")
        except ValueError:
            ctx.json = None
    return ctx


def _asset_version(static_dir: str) -> str:
    """Cache-busting token for static URLs: changes whenever any static file changes."""
    h = hashlib.sha1(__version__.encode())
    for name in sorted(os.listdir(static_dir)):
        st = os.stat(os.path.join(static_dir, name))
        h.update(f"{name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:10]


def _to_response(result) -> Response:
    if isinstance(result, tuple):
        resp, status = result
        resp.status_code = status
        return resp
    return result


def create_app(kb: KnowledgeBase | None = None) -> FastAPI:
    settings = get_settings()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app = FastAPI(title="KnowledgeForge", version=__version__,
                  description="Retrieval-augmented study companion with a proactive tutor.")
    templates = Environment(loader=FileSystemLoader(os.path.join(root, "templates")),
                            autoescape=select_autoescape(["html"]))
    static_dir = os.path.join(root, "static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    asset_v = _asset_version(static_dir)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    app.state.rate_limiter = limiter
    if settings.trusted_proxies:
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"],
                           allow_headers=["*"])

    if not settings.model_configured:
        logger.warning(missing_model_message())

    def get_kb() -> KnowledgeBase:
        return kb if kb is not None else get_knowledge_base()

    app.state.get_kb = get_kb

    def route(path: str, methods=("GET",)):
        """Register a synchronous view; ``<name>`` path segments become path parameters."""
        def decorate(view):
            async def endpoint(request: Request):
                length = request.headers.get("content-length", "")
                if length.isdigit() and int(length) > settings.max_upload_bytes + 64 * 1024:
                    return _to_response(_error(f"File too large. The limit is {settings.max_upload_mb} MB.", 413))
                ctx = await _read_request(request, limiter, settings.max_upload_bytes)

                def run():
                    token = _request_ctx.set(ctx)
                    try:
                        return view(**request.path_params)
                    finally:
                        _request_ctx.reset(token)

                return _to_response(await run_in_threadpool(run))

            endpoint.__name__ = view.__name__
            endpoint.__doc__ = view.__doc__
            api_path = re.sub(r"<(\w+)>", r"{\1}", path)
            app.add_api_route(api_path, endpoint, methods=list(methods), name=f"{view.__name__}_{'_'.join(methods)}",
                              include_in_schema=api_path.startswith("/api/"))
            return view
        return decorate

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", "")[:64] or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        if not request.url.path.startswith(("/docs", "/redoc")):  # the docs UI loads its assets from a CDN
            resp.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; connect-src 'self'; font-src 'self' data:; "
                "frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
            )
        resp.headers["X-Request-ID"] = request_id
        if request.url.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
            logger.info(
                "%s %s -> %s", request.method, request.url.path, resp.status_code,
                extra={
                    "request_id": request_id, "path": request.url.path, "status": resp.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
        return resp

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request, exc):
        message = {404: "Endpoint not found.", 405: "Method not allowed."}.get(exc.status_code, str(exc.detail))
        return JSONResponse({"success": False, "message": message}, status_code=exc.status_code)

    # ── Pages & status ──────────────────────────────────────────────────────
    @route("/")
    def index():
        return HTMLResponse(templates.get_template("index.html").render(
            version=__version__, asset_v=asset_v, max_upload_mb=settings.max_upload_mb,
            max_question_chars=settings.max_question_chars, crawl_max_pages=settings.crawl_site_max_pages,
            crawl_default_pages=settings.crawl_site_default_pages, crawl_max_depth=settings.crawl_site_max_depth,
        ))

    @route("/api/health")
    def health():
        # Liveness only: no external calls, so a slow Gemini/Qdrant never fails it.
        return jsonify({"status": "ok", "service": "knowledgeforge", "version": __version__})

    @route("/api/ready")
    def ready():
        settings_ = get_settings()
        configured = settings_.model_configured
        local = ollama_mod.status() if settings_.local_models else None
        if local is not None:
            configured = local["reachable"] and all(local["models"].values())
        vector_ok = get_kb().health_check()
        redis_ok = redis_health_check()
        all_ready = configured and vector_ok and redis_ok
        return jsonify({
            "ready": all_ready,
            "gemini_configured": configured,
            "provider": settings_.llm_provider,
            "local_models": local,
            "vector_store": get_settings().vector_store,
            "vector_store_healthy": vector_ok,
            "redis_healthy": redis_ok,
            "knowledge_base": get_kb().stats(),
        }), 200 if all_ready else 503

    # ── Knowledge base management ──────────────────────────────────────────
    @route("/api/get-sources")
    @api_endpoint
    def get_sources():
        k = get_kb()
        return jsonify({
            "success": True,
            "sources": k.list_sources(),
            "stats": k.stats(),
            "gemini_configured": get_settings().model_configured,
            "provider": get_settings().llm_provider,
            "render_js": js_render.status(),
        })

    @route("/api/delete-source", methods=("POST",))
    @api_endpoint
    def delete_source():
        source = _required_str(_json_body(), "source", "Source", get_settings().source_name_max_chars)
        removed = get_kb().delete_source(source)
        if not removed:
            return _error("Source not found.", 404)
        return jsonify({"success": True, "message": f"Removed {removed} chunks.", "removed": removed})

    @route("/api/clear-data", methods=("POST",))
    @api_endpoint
    def clear_data():
        get_kb().clear()
        return jsonify({"success": True, "message": "Knowledge base cleared."})

    # -- Research workbench: quads, entity resolution, Bayesian claim beliefs --
    def _research_scope(data) -> set[str] | None:
        return _studio_scope(get_kb(), data)

    @route("/api/research/extract", methods=("POST",))
    @api_endpoint(limited=True)
    def research_extract():
        """Extract quads from the loaded sources. Unchanged passages are skipped unless ``refresh``."""
        data = _json_body()
        k = get_kb()
        _need_content(k)
        name = _opt_str(data, "extractor", 40) or "auto"
        if not _opt_bool(data, "use_model", True):
            name = "pattern"
        gen = None
        if name in ("llm", "auto", "hybrid") and get_settings().model_configured:
            gen = lambda prompt: generate_content(prompt, json_mode=True)  # noqa: E731
        try:
            extractor = extractors.build(name, generate=gen, model=_opt_str(data, "ner_model", 200))
        except extractors.ExtractorUnavailable as exc:
            raise ValidationError(str(exc)) from exc
        passages = workbench.passages_from_kb(k, _research_scope(data))
        stats = workbench.run_extraction(passages, extractor, refresh=_opt_bool(data, "refresh", False),
                                         limit=_opt_int(data, "limit", 200, 1, 2000))
        return jsonify({"success": True, **stats})

    @route("/api/research/extractors", methods=("GET",))
    @api_endpoint
    def research_extractors():
        return jsonify({"success": True, "extractors": extractors.available()})

    def _analysis(data):
        res = workbench.analyze(_research_scope(data))
        if not res["claims"]:
            raise NotFoundError("No claims yet. Run extraction on your sources first.")
        return res

    @route("/api/research/analyze", methods=("POST",))
    @api_endpoint(limited=True)
    def research_analyze():
        data = _json_body()
        res = _analysis(data)
        top = _opt_int(data, "top", 50, 1, 500)
        return jsonify({"success": True, "quads": res["quads"], "fallback_quads": res["fallback_quads"],
                        "entities": res["entities"][:top], "claims": res["claims"][:top],
                        "conflicts": res["conflicts"][:top], "sources": res["sources"], "merges": res["merges"][:top],
                        "ambiguous": res["ambiguous"], "variants": res.get("variants", [])[:top],
                        "numeric_pools": res.get("numeric_pools", [])[:top],
                        "eig_queue": res.get("eig_queue", [])[:10]})

    @route("/api/research/graph", methods=("POST",))
    @api_endpoint(limited=True)
    def research_graph():
        """Whole-graph analysis: centrality, communities, bridge entities, central-but-shaky entities."""
        data = _json_body()
        g_ = research_analysis.analyze_graph(_analysis(data), _opt_float(data, "min_p", research_analysis.MIN_P))
        return jsonify({"success": True, **{k: v for k, v in g_.items() if k != "membership"}})

    @route("/api/research/ask", methods=("POST",))
    @api_endpoint(limited=True)
    def research_ask():
        """Retrieve claims for a question (entity-local plus community-global); answer from them when a model is set."""
        data = _json_body()
        res = _analysis(data)
        question = _required_str(data, "question", "Question", 1000)
        found = research_analysis.retrieve(res, research_analysis.analyze_graph(res), question,
                                           _opt_int(data, "k", 12, 1, 50))
        answer = None
        if found["claims"] and _opt_bool(data, "answer", True) and get_settings().model_configured:
            answer = generate_content(research_analysis.answer_prompt(question, found), system=SYSTEM_INSTRUCTION)
        return jsonify({"success": True, "answer": answer, **found})

    @route("/api/research/entity", methods=("POST",))
    @api_endpoint(limited=True)
    def research_entity():
        data = _json_body()
        res = _analysis(data)
        d = workbench.dossier(res, _required_str(data, "name", "Entity", 200))
        if not d:
            raise NotFoundError("No entity by that name.")
        return jsonify({"success": True, **d})

    @route("/api/research/path", methods=("POST",))
    @api_endpoint(limited=True)
    def research_path():
        data = _json_body()
        res = _analysis(data)
        found = workbench.best_path(res, _required_str(data, "a", "From", 200), _required_str(data, "b", "To", 200),
                                    min_p=_opt_float(data, "min_p", 0.2))
        if not found:
            raise NotFoundError("No believable chain of claims links those two.")
        return jsonify({"success": True, **found})

    @route("/api/research/export", methods=("POST",))
    @api_endpoint(limited=True)
    def research_export():
        """Resolved claims as N-Quads (default) or Neo4j Cypher (``format='cypher'``)."""
        data = _json_body()
        res = _analysis(data)
        fmt = (_opt_str(data, "format", 20) or "nquads").lower()
        min_p = _opt_float(data, "min_p", 0.0)
        if fmt == "cypher":
            body = workbench.to_cypher(res, min_p=min_p)
            return Response(body, media_type="text/plain; charset=utf-8",
                            headers={"Content-Disposition": 'attachment; filename="knowledge_forge.cypher"'})
        body = workbench.to_nquads(res, min_p=min_p)
        return Response(body, media_type="application/n-quads",
                        headers={"Content-Disposition": 'attachment; filename="knowledge_forge.nq"'})

    @route("/api/research/arxiv/search", methods=("POST",))
    @api_endpoint(limited=True)
    def research_arxiv_search():
        data = _json_body()
        papers = research_arxiv.search(_required_str(data, "query", "Query", 300),
                                       _opt_int(data, "max_results", 10, 1, 25),
                                       _opt_str(data, "sort", 20) or "relevance")
        return jsonify({"success": True, "papers": papers})

    @route("/api/research/arxiv/add", methods=("POST",))
    @api_endpoint(limited=True)
    def research_arxiv_add():
        """Add papers (by id or abs/pdf link) to the knowledge base as abstract-level sources."""
        data = _json_body()
        ids = _str_list(data, "ids", 25) or []
        added = research_arxiv.add_to_kb(get_kb(), research_arxiv.lookup(ids))
        if not added:
            raise NotFoundError("Those papers had no abstract to add.")
        return jsonify({"success": True, "added": added})

    @route("/api/research/harvest", methods=("POST",))
    @api_endpoint(limited=True)
    def research_harvest():
        """Bulk-harvest papers for a research topic (arXiv, OpenAlex, or both) and ingest into KB."""
        data = _json_body()
        query = _required_str(data, "query", "Query", 300)
        max_papers = _opt_int(data, "max_papers", 25, 1, 100)
        provider = (_opt_str(data, "provider", 20) or "arxiv").lower()
        papers: list[dict] = []
        if provider in ("arxiv", "both"):
            papers.extend(research_arxiv.harvest_topic(query, max_papers=max_papers))
        if provider in ("openalex", "both"):
            papers.extend(research_arxiv.search_openalex(query, max_results=min(max_papers, 50)))
        added = research_arxiv.add_to_kb(get_kb(), papers)
        return jsonify({"success": True, "harvested": len(papers), "added": len(added), "papers": added[:25]})

    @route("/api/research/synthesis", methods=("POST",))
    @api_endpoint(limited=True)
    def research_synthesis():
        """Literature synthesis: replicated claims, single-source claims, and untested method-dataset gaps."""
        data = _json_body()
        res = _analysis(data)
        syn = research_analysis.literature_synthesis(res, _opt_float(data, "min_p", 0.3))
        return jsonify({"success": True, **syn})

    @route("/api/research/diff", methods=("POST",))
    @api_endpoint(limited=True)
    def research_diff():
        """Compare two sources at the resolved-claim level (shared, divergent, and unique claims)."""
        data = _json_body()
        res = _analysis(data)
        diff = research_analysis.diff_sources(
            res,
            _required_str(data, "source_a", "Source A", 200),
            _required_str(data, "source_b", "Source B", 200),
        )
        return jsonify({"success": True, **diff})

    @route("/api/research/matrix", methods=("POST",))
    @api_endpoint(limited=True)
    def research_matrix():
        """Elicit-style structured extraction matrix across papers."""
        data = _json_body()
        res = _analysis(data)
        rows = research_analysis.extraction_matrix(
            res,
            _opt_float(data, "min_p", 0.0),
            _opt_int(data, "limit", 100, 1, 500),
        )
        return jsonify({"success": True, "rows": rows})

    @route("/api/research/resolve/feedback", methods=("POST",))
    @api_endpoint(limited=True)
    def research_resolve_feedback():
        """Record human must-link / cannot-link feedback for entity resolution."""
        data = _json_body()
        a = _required_str(data, "a", "Entity A", 200)
        b = _required_str(data, "b", "Entity B", 200)
        decision = _required_str(data, "decision", "Decision", 30)
        if decision not in ("must_link", "cannot_link"):
            raise ValidationError("decision must be 'must_link' or 'cannot_link'.")
        saved = workbench.save_constraint(a, b, decision)
        return jsonify({"success": True, "constraints": saved})

    @route("/api/research/bundle/export", methods=("POST",))
    @api_endpoint(limited=True)
    def research_bundle_export():
        """The extracted graph (quads, provenance and short quotes, no source text) as one shareable file."""
        data = _json_body()
        scope = _research_scope(data)
        bundle = research_bundle.export_bundle(_opt_str(data, "title", 200) or "",
                                               _opt_str(data, "description", 2000) or "",
                                               _opt_str(data, "license", 80) or "", scope)
        if not bundle["quads"]:
            raise NotFoundError("No quads to export. Run extraction first.")
        gz = _opt_bool(data, "gzip", False)
        return Response(research_bundle.dumps(bundle, compress=gz),
                        media_type="application/gzip" if gz else "application/json",
                        headers={"Content-Disposition":
                                 f'attachment; filename="graph.kfgraph.json{".gz" if gz else ""}"'})

    @route("/api/research/bundle/import", methods=("POST",))
    @api_endpoint(limited=True)
    def research_bundle_import():
        data = _json_body()
        bundle = data.get("bundle")
        if not isinstance(bundle, dict):
            raise ValidationError("Send the bundle as JSON under the key 'bundle'.")
        result = research_bundle.import_bundle(bundle, _opt_str(data, "prefix", 60) or "")
        workbench.reset_cache()
        return jsonify({"success": True, **result})

    @route("/api/research/clear", methods=("POST",))
    @api_endpoint
    def research_clear():
        research_store.clear()
        workbench.reset_cache()
        return jsonify({"success": True})

    # ── Ingestion ───────────────────────────────────────────────────────────
    @route("/api/add-content", methods=("POST",))
    @api_endpoint(limited=True)
    def add_content():
        data = _json_body()
        source = _required_str(data, "source", "Source content", get_settings().max_text_chars)
        stype = (_opt_str(data, "source_type") or "").lower()
        if stype not in SOURCE_TYPES:
            raise ValidationError(f"Unknown source type '{stype}'. Use one of: {', '.join(SOURCE_TYPES)}.")
        render_js = _opt_str(data, "render_js", 10)
        ensure_model_configured()
        text, detail, effective_type = ingest_text_source(source, stype, render_js)
        if not text:
            raise IngestionError(detail or f"Failed to extract content from {effective_type}.")
        label = source
        if effective_type == "text":
            label = _note_label(source, _opt_str(data, "title", 200))
        return _ingest(get_kb(), text, label[: get_settings().source_name_max_chars], effective_type)

    @route("/api/upload-file", methods=("POST",))
    @api_endpoint(limited=True)
    def upload_file():
        f = _req().files.get("file")
        if not f or not f.filename:
            raise ValidationError("No file provided.")
        filename = safe_filename(f.filename)
        data = f.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            return _error(f"File too large. The limit is {settings.max_upload_mb} MB.", 413)
        if not data:
            raise ValidationError("Uploaded file is empty.")
        detected = sniff_file_type(filename, f.mimetype or "", data[:64])
        if not detected:
            raise ValidationError(
                "Unsupported or mislabelled file. Use PDF, TXT/MD, Anki deck (.apkg), audio (MP3/WAV/M4A/OGG), "
                "video (MP4/WEBM/MOV) or images (PNG/JPG/GIF/WEBP)."
            )
        source_type, mime = detected
        if source_type == "pdf":
            text = ingest_pdf_bytes(data)
        elif source_type == "anki":
            text, source_type = anki_import.apkg_to_text(data), "text"
        elif source_type == "text":
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("latin-1")
        else:
            ensure_model_configured()
            text = ingest_file_via_gemini(data, mime, FILE_PROMPTS[source_type])
        if not text:
            raise IngestionError(f"Could not extract any content from '{filename}'.")
        ensure_model_configured()
        return _ingest(get_kb(), text, filename, source_type, metadata={"filename": filename})

    # ── Q&A and chat ────────────────────────────────────────────────────────
    # ── Whole-site crawl ───────────────────────────────────────────────────
    @route("/api/crawl", methods=("GET",))
    @api_endpoint
    def crawl_list():
        return jsonify({"success": True, "jobs": get_crawl_manager().list()})

    @route("/api/crawl", methods=("POST",))
    @api_endpoint(limited=True)
    def crawl_start():
        data = _json_body()
        s = get_settings()
        url = _required_str(data, "url", "URL", 2000)
        render_js = resolve_render_mode(_opt_str(data, "render_js", 10))
        prefix = _opt_str(data, "path_prefix", 300) or "/"
        if not prefix.startswith("/"):
            raise ValidationError("'path_prefix' must start with '/'.")
        ensure_model_configured()
        job = get_crawl_manager().start(
            get_kb(), url,
            max_pages=_opt_int(data, "max_pages", min(s.crawl_site_default_pages, s.crawl_site_max_pages), 1,
                               s.crawl_site_max_pages),
            max_depth=_opt_int(data, "max_depth", min(2, s.crawl_site_max_depth), 0, s.crawl_site_max_depth),
            include_subdomains=_opt_bool(data, "include_subdomains", False),
            use_sitemap=_opt_bool(data, "use_sitemap", True),
            render_js=render_js,
            path_prefix=prefix,
        )
        return jsonify({"success": True, "job": job.snapshot()}), 202

    @route("/api/crawl/<job_id>", methods=("GET",))
    @api_endpoint
    def crawl_status(job_id):
        return jsonify({"success": True, "job": get_crawl_manager().get(job_id[:40]).snapshot()})

    @route("/api/crawl/<job_id>/cancel", methods=("POST",))
    @api_endpoint
    def crawl_cancel(job_id):
        job = get_crawl_manager().get(job_id[:40])
        job.cancel()
        return jsonify({"success": True, "job": job.snapshot(include_pages=False)})

    @route("/api/crawl/<job_id>/retry", methods=("POST",))
    @api_endpoint(limited=True)
    def crawl_retry(job_id):
        job = get_crawl_manager().get(job_id[:40])
        data = _req().json or {}
        urls = data.get("urls") if isinstance(data, dict) else None
        if urls is not None and (not isinstance(urls, list) or not all(isinstance(u, str) for u in urls)):
            raise ValidationError("'urls' must be a list of strings.")
        n = job.retry(urls[:500] if urls else None)
        if not n:
            return _error("Nothing to retry.", 400)
        return jsonify({"success": True, "retrying": n, "job": job.snapshot(include_pages=False)})

    @route("/api/delete-group", methods=("POST",))
    @api_endpoint
    def delete_group():
        group = _required_str(_json_body(), "group", "Group", 300)
        removed, sources = get_kb().delete_group(group)
        if not removed:
            return _error("Group not found.", 404)
        return jsonify({"success": True, "removed": removed, "sources": sources,
                        "message": f"Removed {sources} pages ({removed} chunks)."})

    # ── Search tab ─────────────────────────────────────────────────────────
    @route("/api/search", methods=("POST",))
    @api_endpoint(limited=True)
    def search_api():
        data = _json_body()
        s = get_settings()
        query = _required_str(data, "query", "Search query", s.max_question_chars)
        filters = {}
        for key in ("sources", "sites", "types", "groups"):
            value = data.get(key)
            if value in (None, "", []):
                continue
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list) or not all(isinstance(v, str) and len(v) <= 2000 for v in value):
                raise ValidationError(f"'{key}' must be a list of strings.")
            filters[key] = set(value[:200])
        k = _opt_int(data, "k", 10, 1, 50)
        per_page = _opt_int(data, "per_page", 3, 1, 10)
        k_base = get_kb()
        if k_base.count() == 0:
            return _error("Knowledge base is empty. Add a web page, document or video first.", 422)
        ensure_model_configured()
        result = search_kb(k_base, query, k=k, per_page=per_page, **filters)
        return jsonify({"success": True, **result})

    @route("/api/ask-question", methods=("POST",))
    @api_endpoint(limited=True)
    def ask_question():
        data = _json_body()
        question = _required_str(data, "question", "Question", get_settings().max_question_chars)
        k = get_kb()
        source = _scope(k, data)
        ensure_model_configured()
        hits = k.hybrid_search(question, source_filter=source)
        if not hits:
            return jsonify({
                "success": True, "question": question, "answer": NO_CONTEXT_ANSWER, "sources": [], "grounded": False,
            })
        answer = generate_content(answer_prompt(question, hits), system=SYSTEM_INSTRUCTION)
        cites = _citations(hits, answer)
        return jsonify({
            "success": True, "question": question, "answer": answer, "sources": cites,
            "grounded": any(c["cited"] for c in cites),
        })

    def _chat_inputs():
        data = _json_body()
        message = _required_str(data, "message", "Message", get_settings().max_question_chars)
        k = get_kb()
        source = _scope(k, data)
        history = _clean_history(data.get("history"), get_settings().chat_history_turns)
        ensure_model_configured()
        hits = k.hybrid_search(message, source_filter=source) if k.count() else []
        return message, hits, chat_prompt(message, hits, history)

    @route("/api/chat", methods=("POST",))
    @api_endpoint(limited=True)
    def chat():
        message, hits, prompt = _chat_inputs()
        answer = generate_content(prompt, system=SYSTEM_INSTRUCTION)
        cites = _citations(hits, answer)
        return jsonify({
            "success": True, "message": message, "answer": answer, "sources": cites,
            "grounded": any(c["cited"] for c in cites),
        })

    @route("/api/chat/stream", methods=("POST",))
    @api_endpoint(limited=True)
    def chat_stream():
        """Server-sent events: ``meta`` (citations), many ``token``, then ``done`` or ``error``."""
        _message, hits, prompt = _chat_inputs()
        tokens = stream_content(prompt, system=SYSTEM_INSTRUCTION)

        def events():
            yield _sse("meta", {"sources": _citations(hits)})
            parts: list[str] = []
            try:
                for piece in tokens:
                    parts.append(piece)
                    yield _sse("token", {"text": piece})
            except KnowledgeForgeError as exc:
                yield _sse("error", {"message": str(exc), "status": exc.status})
                return
            except Exception:
                logger.exception("chat stream failed")
                yield _sse("error", {"message": "The answer stream was interrupted. Please try again.", "status": 500})
                return
            answer = "".join(parts)
            cites = _citations(hits, answer)
            yield _sse("done", {"answer": answer, "sources": cites, "grounded": any(c["cited"] for c in cites)})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @route("/api/chat/clear", methods=("POST",))
    def clear_chat():
        # History lives in the browser; kept for backwards compatibility.
        return jsonify({"success": True, "message": "Chat history cleared."})

    # ── Learning tools ─────────────────────────────────────────────────────
    @route("/api/summarize", methods=("POST",))
    @api_endpoint(limited=True)
    def summarize():
        k = get_kb()
        source = _scope(k, _json_body())
        pool = k.list_chunks(source)
        if not pool:
            return _error("No content to summarize yet. Add a source first.", 404)
        ensure_model_configured()
        text = _balanced_text(pool, get_settings().summary_max_chars)
        return jsonify({
            "success": True,
            "type": "summary",
            "title": f"Summary of {source}" if source else "Summary of all sources",
            "content": generate_content(summary_prompt(text), system=SYSTEM_INSTRUCTION),
        })

    @route("/api/generate-tool-content", methods=("POST",))
    @api_endpoint(limited=True)
    def generate_tool_content():
        data = _json_body()
        tool = _opt_str(data, "tool")
        if tool not in TOOLS:
            raise ValidationError(f"Invalid tool. Use one of: {', '.join(TOOLS)}.")
        tool = TOOL_ALIASES.get(tool, tool)
        topic = _required_str(data, "topic", "Topic", get_settings().tool_topic_max_chars)
        k = get_kb()
        source = _scope(k, data)
        if k.count() == 0:
            return _error("Knowledge base is empty. Add a web page, document or video first.", 422)
        ensure_model_configured()
        hits = k.hybrid_search(topic, source_filter=source)
        if not hits:
            return _error("No relevant content found for this topic. Try another topic or add sources.", 404)
        context = "\n\n".join(h["text"] for h in hits)
        prompt = tool_prompt(tool, topic, context)
        title = f"{tool.replace('_', ' ').title()}: {topic}"
        payload = {"success": True, "type": tool, "title": title, "sources": _citations(hits)}
        if tool in ("mindmap", "flowchart"):
            raw = generate_content(prompt, system=SYSTEM_INSTRUCTION)
            payload["mermaid_code"] = normalize_mermaid(raw, tool)
        elif tool in JSON_TOOLS:
            payload["content"] = _structured(tool, prompt)
            if tool == "flashcards":
                payload["anki_tsv"] = exports.flashcards_anki_tsv(payload["content"])
        else:
            payload["content"] = generate_content(prompt, system=SYSTEM_INSTRUCTION)
        return jsonify(payload)

    @route("/api/extract-entities", methods=("POST",))
    @api_endpoint(limited=True)
    def extract_entities():
        k = get_kb()
        source = _scope(k, _json_body())
        pool = k.list_chunks(source)
        if not pool:
            return _error("No content available yet. Add a source first.", 404)
        ensure_model_configured()
        text = _balanced_text(pool, get_settings().entity_max_chars)
        raw = generate_content(entities_prompt(text), system=SYSTEM_INSTRUCTION, json_mode=True)
        try:
            entities = parse_json_output(raw)
        except LLMError:
            entities = {}
        if not isinstance(entities, dict):
            entities = {}
        clean = {
            str(cat)[:40]: sorted(
                {str(e).strip()[:120] for e in items if isinstance(e, str | int | float) and str(e).strip()}
            )
            for cat, items in entities.items()
            if isinstance(items, list)
        }
        return jsonify({"success": True, "entities": clean})

    # ── Create hub: storyboard + flashcards ───────────────────────────────
    @route("/api/storyboard", methods=("POST",))
    @api_endpoint(limited=True)
    def storyboard():
        data = _json_body()
        k = get_kb()
        topic = _opt_str(data, "topic", get_settings().tool_topic_max_chars)
        scope = _studio_scope(k, data)
        frames = _opt_int(data, "frames", 6, 2, 16)
        style = _opt_str(data, "style", 80) or "clear and friendly"
        _need_content(k)
        ensure_model_configured()
        result = create_mod.generate_storyboard(k, topic=topic, sources=scope, frames=frames, style=style)
        if not result or not result["frames"]:
            return _error("No relevant content found for this storyboard. Try another topic or add sources.", 404)
        return jsonify({"success": True, **result})

    @route("/api/storyboard/frame", methods=("POST",))
    @api_endpoint(limited=True)
    def storyboard_frame():
        data = _json_body()
        k = get_kb()
        frames = data.get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= 30 or not all(isinstance(f, dict) for f in frames):
            raise ValidationError("'frames' must be the storyboard's list of frames.")
        frames = [{"title": studio.text_field(f.get("title"), 120)} for f in frames]
        index = _opt_int(data, "index", 0, 0, len(frames) - 1)
        topic = _opt_str(data, "topic", get_settings().tool_topic_max_chars)
        instruction = _opt_str(data, "instruction", 300)
        scope = _studio_scope(k, data)
        _need_content(k)
        ensure_model_configured()
        result = create_mod.regenerate_frame(k, frames=frames, index=index, topic=topic, instruction=instruction,
                                             sources=scope)
        if not result:
            return _error("No relevant content found for this frame.", 404)
        return jsonify({"success": True, "index": index, **result})

    @route("/api/flashcards", methods=("POST",))
    @api_endpoint(limited=True)
    def flashcards():
        data = _json_body()
        k = get_kb()
        topic = _opt_str(data, "topic", get_settings().tool_topic_max_chars)
        count = _opt_int(data, "count", 10, 1, 50)
        difficulty = _opt_str(data, "difficulty", 10) or "mixed"
        if difficulty not in create_mod.DIFFICULTIES:
            raise ValidationError(f"Difficulty must be one of: {', '.join(create_mod.DIFFICULTIES)}.")
        scope = _studio_scope(k, data)
        _need_content(k)
        ensure_model_configured()
        result = create_mod.generate_flashcards(k, topic=topic, sources=scope, count=count, difficulty=difficulty)
        if not result or not result["cards"]:
            return _error("Could not make flashcards from this content. Try another topic or add sources.", 404)
        return jsonify({"success": True, **result})

    # ── Knowledge graph and friends ───────────────────────────────────────
    def _graph_from(data):
        k = get_kb()
        scope = _studio_scope(k, data)
        topic = _opt_str(data, "topic", get_settings().tool_topic_max_chars)
        max_nodes = _opt_int(data, "max_nodes", 80, 5, graph_mod.MAX_NODES)
        _need_content(k)
        ensure_model_configured()
        g_ = graph_mod.build_graph(k, sources=scope, topic=topic, max_nodes=max_nodes,
                                   use_cache=not _opt_bool(data, "refresh", False))
        if not g_ or not g_["nodes"]:
            raise NotFoundError("No entities found in this content.")
        return k, scope, g_

    @route("/api/graph", methods=("POST",))
    @api_endpoint(limited=True)
    def graph():
        data = _json_body()
        _, _, g_ = _graph_from(data)
        payload = {"success": True, **g_}
        if _opt_bool(data, "include_map", False):
            payload["mermaid_code"] = graph_mod.concept_map(g_)
        return jsonify(payload)

    @route("/api/glossary", methods=("POST",))
    @api_endpoint(limited=True)
    def glossary():
        _, _, g_ = _graph_from(_json_body())
        return jsonify({"success": True, "terms": graph_mod.glossary(g_), "fallback": g_["fallback"]})

    @route("/api/concept-map", methods=("POST",))
    @api_endpoint(limited=True)
    def concept_map():
        _, _, g_ = _graph_from(_json_body())
        return jsonify({"success": True, "mermaid_code": graph_mod.concept_map(g_), "fallback": g_["fallback"]})

    @route("/api/timeline", methods=("POST",))
    @api_endpoint(limited=True)
    def timeline():
        k = get_kb()
        scope = _studio_scope(k, _json_body())
        _need_content(k)
        return jsonify({"success": True, "events": graph_mod.timeline(k, scope)})

    @route("/api/connect", methods=("POST",))
    @api_endpoint(limited=True)
    def connect():
        data = _json_body()
        a = _required_str(data, "a", "First concept", 120)
        b = _required_str(data, "b", "Second concept", 120)
        _, _, g_ = _graph_from(data)
        na, nb, paths = graph_mod.find_paths(g_, a, b)
        if not na or not nb:
            missing = a if not na else b
            return _error(f"'{missing}' is not in the knowledge graph. Pick a node from the graph.", 404)
        names = {n["id"]: n["name"] for n in g_["nodes"]}
        out = [{"nodes": p["nodes"], "names": [names[i] for i in p["nodes"]],
                "edges": [{k_: e[k_] for k_ in ("source", "target", "label", "sources")} for e in p["edges"]],
                "text": graph_mod.describe_path(g_, p)} for p in paths]
        fallback = True
        if out:
            facts = "\n".join(f"Path {i + 1}: {p['text']}" for i, p in enumerate(out))
            evidence = "\n".join(f"- {s['source']}: {s['snippet']}" for p in out[:1] for e in p["edges"]
                                  for s in e["sources"][:1])
            explanation = studio.llm_text(
                f"Explain in 2-4 sentences how '{na['name']}' connects to '{nb['name']}', using only these "
                f"graph paths and evidence. Do not invent facts.\n\n{facts}\n\nEvidence:\n{evidence}")
            fallback = explanation is None
            if not explanation:
                explanation = f"{na['name']} connects to {nb['name']} through: {out[0]['text']}"
                fallback = True
        else:
            explanation = f"No connection between {na['name']} and {nb['name']} was found in the graph."
        return jsonify({"success": True, "from": na["name"], "to": nb["name"], "paths": out,
                        "explanation": explanation, "fallback": fallback})

    @route("/api/related-sources", methods=("POST",))
    @api_endpoint(limited=True)
    def related_sources():
        data = _json_body()
        k = get_kb()
        source = _required_str(data, "source", "Source", get_settings().source_name_max_chars)
        if not k.source_exists(source):
            raise NotFoundError("That source is no longer in your knowledge base.")
        return jsonify({"success": True, "source": source,
                        "related": graph_mod.related_sources(k, source, _opt_int(data, "k", 5, 1, 20))})

    @route("/api/overview", methods=("POST",))
    @api_endpoint(limited=True)
    def overview():
        """Whole-KB summary plus a short summary and key topics per source."""
        data = _json_body()
        k = get_kb()
        scope = _studio_scope(k, data)
        _need_content(k)
        ensure_model_configured()
        chunks = [c for c in k.list_chunks() if scope is None or c["source"] in scope]
        all_texts = [c["text"] for c in k.list_chunks()]
        by_src: dict[str, list[dict]] = defaultdict(list)
        for c in chunks:
            by_src[c["source"]].append(c)
        per_source = [{"source": s, "chunks": len(cs), "key_topics": graph_mod.keywords([c["text"] for c in cs],
                                                                                         all_texts, 8)}
                      for s, cs in list(by_src.items())[:40]]
        summarize_each = _opt_bool(data, "per_source_summaries", True)
        fallback = False
        prompt = ("Summarise each numbered source in one or two sentences, then the whole collection in one "
                  'paragraph. Return ONLY JSON: {"sources": [{"n": int, "summary": str}], "overall": str, '
                  '"key_topics": [up to 8 short topics]}.\n\n')
        budget = max(1500, get_settings().summary_max_chars // max(1, len(per_source)))
        prompt += "\n\n".join(f'<source n="{i + 1}">\n{_balanced_text(by_src[p["source"]], budget)}\n</source>'
                               for i, p in enumerate(per_source))

        def validate(d):
            if not isinstance(d, dict) or not isinstance(d.get("overall"), str):
                return None
            return d

        got = studio.llm_json(prompt, validate, '{"sources": [{"n": int, "summary": str}], "overall": str, '
                                                '"key_topics": [str]}') if summarize_each else None
        if got:
            sums = {s.get("n"): studio.text_field(s.get("summary"), 600) for s in got.get("sources") or []
                    if isinstance(s, dict)}
            for i, p in enumerate(per_source):
                p["summary"] = sums.get(i + 1, "")
            overall = studio.text_field(got["overall"], 3000)
            topics = [studio.text_field(t, 60) for t in got.get("key_topics") or [] if isinstance(t, str)][:8]
        else:
            fallback = True
            for p in per_source:
                first = studio.sentences(by_src[p["source"]][0]["text"])
                p["summary"] = " ".join(first[:2])[:400]
            overall = (f"{len(per_source)} source(s) covering: " + ", ".join(graph_mod.keywords(
                [c["text"] for c in chunks], all_texts, 10)) + ".")
            topics = graph_mod.keywords([c["text"] for c in chunks], all_texts, 8)
        return jsonify({"success": True, "overall": overall, "key_topics": topics, "sources": per_source,
                        "fallback": fallback})

    # ── Learn: study path, learner model, planner, lessons ────────────────
    def _study_graph(data):
        data = {**data, "max_nodes": data.get("max_nodes", 60)}
        k, scope, g_ = _graph_from(data)
        path = learning.study_path(g_)
        if not path["concepts"]:
            raise NotFoundError("No concepts to study were found in this content.")
        return k, scope, g_, path

    def _learn_ctx(data):
        learner = learning.check_learner_id(data.get("learner"))
        k, scope, _, path = _study_graph(data)
        return k, scope, learner, path

    def _concept_id(data) -> str:
        cid = _required_str(data, "concept", "Concept", 200)
        return cid

    @route("/api/learn/plan", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_plan():
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        state = learning.load_learner(learner)
        minutes = _opt_int(data, "minutes", 30, 10, 90)
        calm = belief.profile(state)["calm"]
        items = belief.calm_plan(path, state, minutes) if calm else learning.plan_block(path, state, minutes)
        decisions = learning.plan_decisions(path, state, items, minutes)
        learning.log_plan(state, items, decisions)
        learning.save_learner(learner, state)
        prog = learning.progress(path, state)
        if calm:
            prog["streak"] = 0  # calm mode shows no streak pressure
        return jsonify({"success": True, "calm": calm, "items": items, "minutes": sum(i["minutes"] for i in items),
                        "digest": learning.digest(path, items), "edited": path["edited"], "decisions": decisions,
                        "progress": {k: prog[k] for k in ("mastered", "learning", "new", "due", "streak")},
                        "total": len(path["order"]), "fallback": path["fallback"]})

    @route("/api/learn/lesson", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_lesson():
        data = _json_body()
        k, scope, learner, path = _learn_ctx(data)
        mode = _opt_str(data, "mode", 30) or "first_principles"
        state = learning.load_learner(learner)
        cid = _concept_id(data)
        lesson = learning.build_lesson(k, path, cid, state, sources=scope, mode=mode,
                                       deeper=_opt_bool(data, "deeper", False))
        concepts = [{"concept": c, "name": path["concepts"][c]["name"]} for c in path["order"] if c != cid]
        return jsonify({"success": True, **lesson, "neighborhood": learning.neighborhood(path, cid, state),
                        "concepts": concepts})

    @route("/api/learn/answer", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_answer():
        data = _json_body()
        learner = learning.check_learner_id(data.get("learner"))
        cid = _concept_id(data)
        q = data.get("question")
        if not isinstance(q, dict) or q.get("type") not in ("mcq", "recall", "explain"):
            raise ValidationError("question must be a lesson question object.")
        result = learning.grade(q, data.get("given"))
        state = learning.load_learner(learner)
        s = learning.record_answer(state, cid, result["correct"], q["type"], str(q.get("question", "")),
                                   str(data.get("given", "")), missing=result.get("missing"))
        ms = data.get("ms")
        ms = float(ms) if isinstance(ms, int | float) and not isinstance(ms, bool) and 0 < ms < 3_600_000 else None
        load = belief.update_load(state, result["correct"], ms)
        spread, causes = [], []
        try:
            path = _study_graph(data)[3]
        except (NotFoundError, ValidationError):
            path = None
        if path and cid in path["concepts"]:
            if not result["correct"]:
                causes = belief.root_cause(path, state, cid)[:3]
            spread = belief.spread(path, state, cid, result["correct"])
        learning.save_learner(learner, state)
        return jsonify({"success": True, **result, "mastery": s["p"],
                        "label": learning.mastery_label(s["p"], s["attempts"]),
                        "likely_gaps": causes, "also_updated": spread[:5],
                        "overloaded": load >= belief.OVERLOAD_AT})

    @route("/api/learn/profile", methods=("POST",))
    @api_endpoint
    def learn_profile():
        data = _json_body()
        learner = learning.check_learner_id(data.get("learner"))
        state = learning.load_learner(learner)
        interests = data.get("interests")
        if interests is not None and not isinstance(interests, list):
            raise ValidationError("interests must be a list of short phrases.")
        prof = belief.set_profile(state, _opt_bool(data, "calm", False) if "calm" in data else None, interests)
        learning.save_learner(learner, state)
        return jsonify({"success": True, **prof})

    @route("/api/learn/probe", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_probe():
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        state = learning.load_learner(learner)
        return jsonify({"success": True, "probes": belief.next_probe(path, state, 3)})

    @route("/api/learn/placement", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_placement():
        """The next question of the placement quiz, or the result. ``asked`` lists the concepts asked so far."""
        data = _json_body()
        k, scope, learner, path = _learn_ctx(data)
        asked = data.get("asked") or []
        if not isinstance(asked, list) or not all(isinstance(c, str) for c in asked):
            raise ValidationError("asked must be a list of concept ids.")
        state = learning.load_learner(learner)
        probe = belief.next_placement(path, state, asked)
        if not probe:
            ready = [c["name"] for cid, c in path["concepts"].items() if learning.mastery(state, cid) >= learning.READY]
            return jsonify({"success": True, "done": True, "ready": ready, "total": len(path["concepts"])})
        lesson = learning.build_lesson(k, path, probe["concept"], state, sources=scope, mode="review")
        # A lucky guess would misplace the learner, so a written answer comes before multiple choice.
        question = min(lesson["questions"], key=lambda q: learning.P_GUESS[q["type"]])
        return jsonify({"success": True, "done": False, "concept": probe["concept"], "name": probe["name"],
                        "reason": probe["reason"], "question": question, "max": belief.PLACEMENT_QUESTIONS,
                        "fallback": lesson["fallback"]})

    @route("/api/learn/complete", methods=("POST",))
    @api_endpoint
    def learn_complete():
        data = _json_body()
        learner = learning.check_learner_id(data.get("learner"))
        cid = _concept_id(data)
        total = _opt_int(data, "total", 0, 0, 20)
        correct = _opt_int(data, "correct", 0, 0, 20)
        if total == 0 or correct > total:
            raise ValidationError("correct and total must describe the questions you answered.")
        state = learning.load_learner(learner)
        s = learning.schedule(state, cid, correct / total)
        learning.save_learner(learner, state)
        return jsonify({"success": True, "due": s["due"], "interval_days": s["interval"], "mastery": s["p"],
                        "label": learning.mastery_label(s["p"], s["attempts"])})

    @route("/api/learn/progress", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_progress():
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        return jsonify({"success": True, **learning.progress(path, learning.load_learner(learner)),
                        "fallback": path["fallback"]})

    @route("/api/learn/before", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_before():
        """Walk prerequisite links back from a concept: everything to know first, in study order."""
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        query = _required_str(data, "query", "Concept", 200)
        return jsonify({"success": True, **learning.before_concept(path, query, learning.load_learner(learner))})

    @route("/api/learn/edges", methods=("GET",))
    @api_endpoint
    def learn_edges():
        return jsonify({"success": True, **learning.load_overrides()})

    @route("/api/learn/edges", methods=("POST",))
    @api_endpoint
    def learn_edit_edge():
        """Fix the study order: ``{"action": "add"|"remove", "concept": X, "requires": Y}``."""
        data = _json_body()
        overrides = learning.edit_edge(_required_str(data, "action", "Action", 10),
                                       _required_str(data, "concept", "Concept", 200),
                                       _required_str(data, "requires", "Prerequisite", 200))
        return jsonify({"success": True, **overrides})

    @route("/api/learn/export", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_export():
        """The learner's mastery, mistakes and the study path they were measured against."""
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        state = learning.load_learner(learner)
        return jsonify({"success": True, "format": "knowledgeforge-progress/1", "exported_at": time.time(),
                        "progress": learning.progress(path, state), "learner_state": state,
                        "edges": learning.load_overrides()})

    @route("/api/learn/graph-export", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_graph_export():
        """The concept graph and study order as JSON or GraphML, with the learner's mastery if given."""
        data = _json_body()
        _, _, g_, path = _study_graph(data)
        state = learning.load_learner(learning.check_learner_id(data["learner"])) if data.get("learner") else None
        doc = exports.graph_document(path, g_, state)
        if (_opt_str(data, "format", 10) or "json") == "graphml":
            return jsonify({"success": True, "filename": "knowledgeforge-graph.graphml",
                            "mime": "application/graphml+xml", "content": exports.graphml(doc)})
        return jsonify({"success": True, "filename": "knowledgeforge-graph.json", "mime": "application/json",
                        "content": json.dumps(doc, ensure_ascii=False, indent=2)})

    @route("/api/learn/anki", methods=("POST",))
    @api_endpoint(limited=True)
    def learn_anki():
        """Concept and mistake cards as an Anki import file."""
        data = _json_body()
        _, _, learner, path = _learn_ctx(data)
        text, n = exports.anki_tsv(path, learning.load_learner(learner))
        return jsonify({"success": True, "filename": "knowledgeforge-anki.txt", "mime": "text/plain",
                        "content": text, "notes": n})

    @route("/api/packs", methods=("GET",))
    @api_endpoint
    def list_packs():
        return jsonify({"success": True, "packs": packs_mod.list_packs()})

    @route("/api/packs/install", methods=("POST",))
    @api_endpoint(limited=True)
    def install_pack():
        """Ingest a domain pack's sources and seed its prerequisites."""
        pack = packs_mod.load_pack(_required_str(_json_body(), "id", "Pack id", 64))
        return _install(pack)

    @route("/api/packs/import", methods=("POST",))
    @api_endpoint(limited=True)
    def import_pack():
        """Install a pack file someone shared: ``{"pack": {...}, "save": true}`` also adds it to the library."""
        data = _json_body()
        pack = packs_mod.validate_pack(data.get("pack"))
        if _opt_bool(data, "save", False):
            packs_mod.save_pack(pack)
        return _install(pack)

    @route("/api/packs/export", methods=("POST",))
    @api_endpoint(limited=True)
    def export_pack():
        """The knowledge base as a shareable pack: source text, the study order's links and the graph."""
        data = _json_body()
        k = get_kb()
        _need_content(k)
        path = graph_doc = None
        try:
            _, _, g_, path = _study_graph(data)
            graph_doc = exports.graph_document(path, g_)
        except KnowledgeForgeError:
            logger.info("Pack export without a study path: the graph could not be built.")
        pack = packs_mod.export_pack(k, data, path, graph_doc, _studio_scope(k, data))
        return jsonify({"success": True, "filename": f"{pack['id']}.json", "mime": "application/json",
                        "content": json.dumps(pack, ensure_ascii=False, indent=1),
                        "sources": len(pack["sources"]), "prerequisites": len(pack["prerequisites"])})

    def _install(pack):
        ensure_model_configured()
        k = get_kb()

        def ingest(src):
            label = src.get("url") or src.get("title") or "pack note"
            try:
                if src["type"] == "text":
                    label = src["title"] or src.get("url") or _note_label(src["text"], None)
                    text, detail, stype = src["text"], None, "text"
                else:
                    text, detail, stype = ingest_text_source(src["url"], src["type"], None)
                if not text:
                    return label, 0, detail or "No text could be extracted."
                res = store_text(k, text, label[: get_settings().source_name_max_chars], stype, {"pack": pack["id"]})
                return label, res["added"], None
            except KnowledgeForgeError as exc:
                return label, 0, str(exc)

        result = packs_mod.install_pack(pack, ingest)
        graph_mod.reset_graph_cache()
        ok = len(result["sources"]) - result["failed"]
        return jsonify({"success": True, **result,
                        "message": f"Added {result['added']} chunks from {ok} of {len(result['sources'])} sources "
                                   f"in {pack['name']}."})

    @route("/api/learn/reset", methods=("POST",))
    @api_endpoint
    def learn_reset():
        learning.reset_learner(learning.check_learner_id(_json_body().get("learner")))
        return jsonify({"success": True, "message": "Your progress was reset."})

    @route("/api/cluster-topics", methods=("GET",))
    @api_endpoint(limited=True)
    def cluster_topics():
        k = get_kb()
        minimum = get_settings().cluster_min_chunks
        if k.count() < minimum:
            return _error(f"Need at least {minimum} content chunks to cluster. Add more content first.", 400)
        ensure_model_configured()
        chunks, embeddings = k.get_embeddings_for_clustering()
        image, labels = render_cluster_plot(chunks, embeddings, get_settings().cluster_max_topics)
        return jsonify({"success": True, "image": image, "labels": labels})

    return app


def render_cluster_plot(chunks: list[dict], embeddings: np.ndarray, max_topics: int = 5) -> tuple[str, list[str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    n_clusters = max(2, min(max_topics, embeddings.shape[0] // 2))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(embeddings)
    labels = []
    for i in range(n_clusters):
        members = np.where(km.labels_ == i)[0][:3]
        sample = " ".join(chunks[int(j)]["text"] for j in members)
        try:
            labels.append(clean_label(generate_content(cluster_label_prompt(sample))))
        except KnowledgeForgeError:
            labels.append(f"Topic {i + 1}")
    reduced = PCA(n_components=2).fit_transform(embeddings)

    palette = [
        "#7a2e26", "#3d5a3a", "#80601a", "#2f4a63", "#6b4a6e", "#9a5b2e", "#4f6b62", "#7d6b4f", "#5b3f2f", "#4a5560",
    ]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.set_facecolor("#fbf8f1")
    for i in range(n_clusters):
        mask = km.labels_ == i
        ax.scatter(reduced[mask, 0], reduced[mask, 1], s=90, alpha=0.85, color=palette[i % len(palette)],
                   edgecolors="#fbf8f1", linewidths=0.6, label=labels[i])
    ax.set_title("Topic clusters in your knowledge base", fontsize=14, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_alpha(0.2)
    ax.legend(title="Topics", loc="best", frameon=True)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="#fbf8f1")
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}", labels


configure_logging()
