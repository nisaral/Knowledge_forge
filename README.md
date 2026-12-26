# KnowledgeForge

**An open-source, local-first tutor for anything you want to learn.** Point it at your own sources and it
plans what to study next, teaches it in short cited lessons, checks you, and schedules reviews. The curriculum
graph, the teaching decisions and your learning data are all yours to inspect, edit and take elsewhere.

[![CI](https://github.com/nisaral/Knowledge_forge/actions/workflows/ci.yml/badge.svg)](https://github.com/nisaral/Knowledge_forge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Stars](https://img.shields.io/github/stars/nisaral/Knowledge_forge?style=flat)](https://github.com/nisaral/Knowledge_forge/stargazers)

<sub>Built in the open for students, self-learners, researchers and study groups. MIT licensed. No account required.</sub>

## Why open

Closed study apps keep three things to themselves: the curriculum, your data and the reasons behind what they
teach you. KnowledgeForge does the opposite.

| | Typical closed study app | KnowledgeForge |
|---|---|---|
| Curriculum graph | Hidden | Visible, editable, exportable as JSON or GraphML |
| Why you're studying this | Not explained | Every plan says which rules picked each item and what's blocked |
| Your learning data | Locked in | Progress, graph, Anki cards and packs all export |
| Content | Vendor-curated | Community domain packs anyone can fork and improve |
| Where it runs | Their cloud | Your machine; fully offline with Ollama |
| Conflicting sources | Blended into one answer | Flagged, with both passages cited |

KnowledgeForge is a small FastAPI app for retrieval-augmented learning. You add sources (web pages, YouTube
transcripts, pasted text, PDFs, Markdown, audio, video and images), then chat with them and get cited
answers. It can also produce summaries, flashcards, quizzes, Mermaid flowcharts, entity lists and topic
clusters. Gemini handles embeddings and generation by default; set `LLM_PROVIDER=ollama` to run everything
on local models instead, with no key and nothing leaving your machine.

The Learn tab hides nothing. You can see the concept graph it teaches from, where every prerequisite link came
from, and why each item is in today's block. You can correct the order, and export your progress, the graph
(JSON or GraphML), Anki cards or a shareable domain pack.

![Today's study block in the Learn tab](docs/screenshot-learn-plan-light.png)

| Where a concept sits: each link, its relation and who made it | A lesson that flags where its sources disagree (dark) |
|---|---|
| ![Neighbourhood and data exports](docs/screenshot-neighbourhood-light.png) | ![Lesson](docs/screenshot-lesson-dark.png) |

| Cited chat | Knowledge graph | Phone (375 px) |
|---|---|---|
| ![Chat](docs/screenshot-chat-light.png) | ![Graph](docs/screenshot-graph-light.png) | ![Mobile](docs/screenshot-mobile-learn.jpg) |

The screenshots use a demo server with a mocked model, so the answers in them are illustrative.

**Live demo:** [knowledge-forge.onrender.com](https://knowledge-forge.onrender.com). Click **Try it with sample notes** to go straight to a study plan (Render free tier: the first load may take about 60 seconds while the server wakes up, and the shared demo can hit Gemini rate limits).

## 30-second quickstart (Docker)

You need Docker and a [Gemini API key](https://aistudio.google.com/), or a running [Ollama](https://ollama.com) (see [Local models](#local-models)).

```bash
git clone https://github.com/nisaral/Knowledge_forge.git && cd Knowledge_forge
GEMINI_API_KEY=your-key docker compose up --build   # app + Qdrant + Redis -> http://localhost:8000
```

Single container, local FAISS store, no Qdrant/Redis:

```bash
docker build -t knowledge-forge -f dockerfile . && docker run --rm -p 8000:8000 -e VECTOR_STORE=local -e GEMINI_API_KEY=your-key knowledge-forge
```

## Features

- **Learn (proactive tutor):** instead of waiting for a question, the Learn tab plans your next 20–45 minute block. It builds a prerequisite order over the concepts in your sources, tracks how well you know each one, and picks due reviews first, then gaps under topics you keep missing, then new topics once what they build on is in place. Each lesson is short on purpose (a goal, an explanation capped at 60–120 words with `[n]` citations, one example and three questions). "Go deeper" gives a longer version only when you ask. See [How the tutor works](#how-the-tutor-works).
- **Open by default:** the prerequisite graph, the planner's rules and choices, and your learner data are all visible and exportable: progress as JSON, the graph as JSON or GraphML (Gephi, yEd, Cytoscape, networkx), cards for Anki, and the whole knowledge base as a domain pack someone else can import.
- **Local models:** `LLM_PROVIDER=ollama` moves generation and embeddings to an Ollama server, so chat, the graph and the Learn loop run offline once your sources are in.
- **Ingestion:** web pages (SSRF-guarded, re-checked on every redirect), YouTube transcripts, text, `.txt`/`.md`, PDFs (PyMuPDF, with a Gemini fallback for scanned files), and audio, video and images (Gemini file API; not available with local models).
- **Hybrid retrieval:** BM25 and dense (FAISS or Qdrant) scores are fused with weights. An optional Gemini re-rank step follows. Chunks are deduplicated by content hash.
- **Grounded chat:** answers carry `[n]` citations that link to source snippets. Multi-turn history is stored in the browser (localStorage), and you can scope a chat to a single source.
- **Study tools:** summary; a scored multiple-choice quiz with explanations and review (`mock_test` is an alias); a flip-card flashcard deck with progress, shuffle and keyboard control; Mermaid flowcharts and mind maps with zoom, pan, fit, and SVG/PNG export; storyboard; study plan; entity extraction and topic clustering (k-means plot).
- **Chat UI:** answers stream token by token over Server-Sent Events (`/api/chat/stream`), and you can stop them. Each message has copy and regenerate buttons and a timestamp. Hovering or focusing a `[n]` citation previews its passage. Passages the answer did not cite are dimmed, and an answer that cites none is flagged "Not from your sources". Suggested questions are built from your latest sources. The view scrolls with the stream only while you are at the bottom; otherwise a "Latest" button appears.
- **UI:** vanilla JS with no build step. It has light and dark themes (the choice is saved and defaults to the system setting), drag-and-drop upload, toasts, skeleton loaders, and empty and error states with retry. Layouts are responsive from 360 px phones to desktops. It includes a skip link, ARIA tabs, live regions and labelled controls. Markdown is rendered XSS-safely, Mermaid runs with `securityLevel: strict`, and there are no inline scripts, so the CSP `script-src 'self'` holds.
- **Keyboard shortcuts:** `/` focuses the composer, `Ctrl/⌘+K` adds a link, `Alt+1..3` switches tabs, `Esc` stops generation, `Space` and `←`/`→` drive the flashcards, and `?` lists all the shortcuts.

## Architecture

```mermaid
flowchart LR
  UI[Browser UI<br/>templates + static JS] -->|JSON API| WEB[knowledge_forge.web<br/>FastAPI app factory]
  WEB --> ING[ingestion<br/>web / YouTube / files]
  ING --> CH[chunking]
  CH --> KB[KnowledgeBase<br/>dedupe + hybrid search]
  KB --> EMB[embeddings<br/>Gemini]
  KB --> VS[(vector store<br/>FAISS local or Qdrant)]
  KB --> BM[BM25]
  KB -. optional .-> RR[LLM re-rank]
  WEB --> LLM[llm + prompts<br/>Gemini generation]
  KB -. multi-worker cache version .-> R[(Redis)]
```

| Module | Responsibility |
|---|---|
| `app.py` | Thin entry point (`app = create_app()`), served by gunicorn with Uvicorn workers as `app:app` |
| `knowledge_forge/config.py` | Typed settings loaded from environment variables |
| `knowledge_forge/web.py` | FastAPI routes, validation and error handling (interactive docs at `/docs`) |
| `knowledge_forge/ingestion.py` | URL validation, crawling, transcripts and file extraction |
| `knowledge_forge/knowledge_base.py` | Chunk storage, deduplication and hybrid search |
| `knowledge_forge/vector_store/` | Local FAISS store and Qdrant store |
| `knowledge_forge/llm.py`, `prompts.py` | Gemini calls with retries, and prompt templates |
| `knowledge_forge/learning.py` | Prerequisite path, learner model (BKT + SM-2), session planner, lessons and grading |
| `knowledge_forge/exports.py` | Concept graph as JSON/GraphML and Anki cards |
| `knowledge_forge/packs.py` | Domain packs: validate, list, install, export and import |
| `knowledge_forge/ollama.py` | Local generation and embeddings through Ollama (`LLM_PROVIDER=ollama`) |

## How the tutor works

1. **Study path.** The knowledge graph's concepts (dates are skipped) are sent to the model, which lists the direct prerequisites of each one. Names it invents are dropped, cycles are broken, and the result is a topological order. Without the model, edge labels such as "is based on", "requires" or "enables" give the order.
2. **Learner model.** Each answer updates that concept's mastery with Bayesian Knowledge Tracing; a lucky guess on a 4-option question counts for less than a correct written answer. Finishing a lesson schedules the next review with SM-2. Progress is one JSON file per learner under `DATA_DIR/learners/`, keyed by an id the browser keeps in localStorage. There are no accounts, so anyone with that id can see or reset the progress.
3. **Planner.** `POST /api/learn/plan` returns at most five items that fit the time budget: due reviews (5 min), "fill a gap" items for a weak prerequisite under a concept you've missed twice (8 min), then new concepts whose prerequisites are at 60% mastery or more (10 min).
4. **Lessons and grading.** Lessons are generated from the six passages that best match the concept. Multiple-choice answers are checked exactly. Written answers get a score from 0 to 1 and a list of the specific points they left out; those points are remembered, so a later "fill a gap" item can say what you missed last time. Without the model, a key-point overlap check grades instead. If the model fails, lessons are built from the source sentences and marked as such.
5. **Teach it back.** In this style the lesson ends with one prompt: explain the concept as if teaching a friend. The explanation is graded against key points taken from the lesson and its sources.
6. **The graph is visible and editable.** Each lesson shows what comes before and after it, two links deep, with your mastery of each, the graph relation behind each link (for example "is based on", and how many passages state it) and who made the link: the model, the graph's own labels, or you. Every plan item has a "Why this order?" panel (its position, what it builds on and how well you know those, and how many later concepts it unblocks). "What do I need before…" walks the prerequisite links back from any concept. If the order is wrong, remove a link or add one from the lesson; edits are stored in `DATA_DIR/study_edges.json`, apply to everyone using the knowledge base, and survive graph rebuilds because they match concepts by name.

7. **Decisions are logged.** Each plan comes with "How this block was chosen": how many concepts were mastered, ready, blocked or due, where the study order came from, the rules applied with their thresholds, what is waiting on which prerequisite, and what was ready but did not fit. The last 30 plans are kept in your learner file and included in the progress export.
8. **Conflicts are surfaced, not blended.** When two retrieved passages contradict each other, the lesson says so in a "Your sources disagree" note that cites both, instead of merging them into one claim. Every question has to be answered before a lesson counts as done.

Endpoints (all documented at `/docs`): `POST /api/learn/plan`, `/lesson`, `/answer`, `/complete`, `/progress`, `/before`, `/export`, `/graph-export`, `/anki` and `/reset`; `GET`/`POST /api/learn/edges`; `GET /api/packs`, `POST /api/packs/install`, `/api/packs/import` and `/api/packs/export`.

### Exports

| What | Format | Use it in |
|---|---|---|
| Progress | `knowledgeforge-progress/1` JSON: mastery, review schedule, mistakes, past plans, edge edits | Backups, your own analysis |
| Concept graph | `knowledgeforge-graph/1` JSON or GraphML: concepts with mastery, graph relations, prerequisite links with their origin | Gephi, yEd, Cytoscape, networkx |
| Anki cards | Tab-separated notes with a header Anki reads (deck, note type, tags) | Anki's File › Import; FSRS or SM-2 takes over scheduling there |
| Domain pack | `knowledgeforge-pack/1` JSON: every source's text (URLs kept), the links behind the study order, the concept graph | Another KnowledgeForge install, offline |

### Domain packs

A pack is a JSON file in `packs/` with sources (web pages, YouTube links or inline notes), a default teaching style and prerequisite seeds such as "Backpropagation requires Chain rule". Packs carry a `version` number, and exported packs also include the concept graph so people can review it before importing. Installing one from the Learn tab ingests its sources like any other and records the seeds as study-order links. Seeds match concepts by name, so they only apply to concepts the graph actually extracts. Five packs ship as examples: `ml-fundamentals`, `upsc-polity`, `paper-reading`, `intro-statistics` and `linear-algebra` (all Wikipedia pages). To add your own, copy one and open a pull request; `tests/test_packs.py` checks every shipped pack is valid.

"Share as a pack" in the Learn tab turns your current knowledge base into a pack file. It stores each source's text, so importing it needs no network. "Import a pack file" installs one, and can keep it in your packs list. Your mastery is never included in a pack.

## Local models

```bash
ollama pull qwen2.5:7b && ollama pull nomic-embed-text
LLM_PROVIDER=ollama python app.py
```

Generation and embeddings then go to `OLLAMA_URL` (default `http://localhost:11434`) and nothing else is called. `nomic-embed-text` returns 768-dimensional vectors, which matches the default `EMBED_DIM`. If you pick another embedding model, set `EMBED_DIM` to its size; a mismatch stops with a message that names the right value. Embeddings from different models can't be mixed, so re-add your sources after switching provider. Audio, video, image and scanned-PDF ingestion use Gemini's file API and are not available with local models. `/api/ready` reports whether Ollama is reachable and whether both models are pulled.

### Local models in Docker Compose

No API key needed. From a fresh clone:

```bash
LLM_PROVIDER=ollama docker compose --profile local up -d
docker compose --profile local exec ollama ollama pull qwen2.5:7b
docker compose --profile local exec ollama ollama pull nomic-embed-text
```

The `local` profile starts an `ollama` service next to the app (Qdrant and Redis start either way). The app is told `LLM_PROVIDER=ollama` and `OLLAMA_URL=http://ollama:11434`, so generation and embeddings stay inside the Compose network and nothing leaves your machine. Models are kept in a named `ollama_data` volume, so you only pull them once. Once both pulls finish, the Learn loop works with no restart and no API key. Without the profile (`docker compose up`) the app runs exactly as before on Gemini. Stop everything, Ollama included, with `docker compose --profile local down`.

## Setup

Requires Python 3.10–3.12 and either a [Gemini API key](https://aistudio.google.com/) or [local models](#local-models).

```bash
git clone https://github.com/nisaral/Knowledge_forge.git
cd Knowledge_forge
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in GEMINI_API_KEY
```

## Run

```bash
python app.py                                   # dev server on http://127.0.0.1:5000 (HOST/PORT/DEBUG=true reloads)
gunicorn -c gunicorn.conf.py app:app            # production-style
docker compose up --build                       # app + Qdrant + Redis on :8000
```

### Rate limits across workers

Point each worker at the same `REDIS_URL` to share one rolling 60-second window per client IP
across LLM-backed endpoints. Docker Compose already sets this. Redis must allow Lua scripts
(`EVAL`) and sorted sets. Idle counters expire after a minute.

If Redis is unset or unavailable, each worker enforces its own in-memory limit. The local
windows are independent of Redis, so requests during an outage can exceed the shared limit.
Set `RATE_LIMIT_PER_MINUTE=0` to disable both paths.

## Configuration

All settings come from environment variables. `.env.example` lists them all.

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | – | Required unless `LLM_PROVIDER=ollama` (`GOOGLE_API_KEY` is also accepted) |
| `LLM_PROVIDER` | `gemini` | `ollama` runs generation and embeddings on a local Ollama server |
| `OLLAMA_URL` / `OLLAMA_MODEL` / `OLLAMA_EMBED_MODEL` | `http://localhost:11434` / `qwen2.5:7b` / `nomic-embed-text` | Used when `LLM_PROVIDER=ollama` |
| `GEN_MODEL` / `EMBED_MODEL` | `gemini-3.6-flash` / `models/gemini-embedding-001` | |
| `EMBED_DIM` | `768` | |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `50` | In words |
| `SEMANTIC_WEIGHT` / `BM25_WEIGHT` | `0.7` / `0.3` | Fusion weights |
| `TOP_K_COARSE` / `TOP_K_FINAL` | `12` / `5` | |
| `RERANK` | `true` | LLM re-ranking of the coarse hits |
| `CHAT_HISTORY_TURNS` | `6` | |
| `VECTOR_STORE` | `local` | `local` (FAISS on disk in `DATA_DIR`) or `qdrant` |
| `DATA_DIR` | `data` | |
| `QDRANT_URL` / `QDRANT_API_KEY` / `QDRANT_COLLECTION` | `http://localhost:6333` / – / `knowledge_forge` | |
| `REDIS_URL` | – | Optional. Coordinates caches and rate limits across workers |
| `MAX_UPLOAD_MB` | `50` | |
| `ALLOW_PRIVATE_URLS` | `false` | Leave off unless you trust every user |
| `CORS_ORIGINS` | – | Comma-separated; CORS is off when this is empty |
| `MIN_RELEVANCE` | `0.0` | Drop fused hits scoring below this (0–1) |
| `EMBED_FALLBACK_MODELS` | `models/gemini-embedding-001` | Comma-separated embedding models to try if `EMBED_MODEL` is unavailable |
| `LLM_TEMPERATURE` / `LLM_MAX_OUTPUT_TOKENS` | `0.3` / `0` (model default) | |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-request timeout for Gemini calls |
| `LLM_MAX_RETRIES` / `LLM_RETRY_BASE_SECONDS` / `LLM_RETRY_MAX_SECONDS` | `3` / `1.0` / `8.0` | Exponential backoff with jitter on 408/429/5xx and timeouts |
| `SUMMARY_MAX_CHARS` / `ENTITY_MAX_CHARS` | `24000` / `6000` | Context budget, sampled evenly across sources |
| `CLUSTER_MIN_CHUNKS` / `CLUSTER_MAX_TOPICS` | `5` / `5` | Topic map |
| `CRAWL_TIMEOUT_SECONDS` / `CRAWL_MAX_BYTES` / `CRAWL_MAX_REDIRECTS` | `15` / `5242880` / `5` | Every redirect hop and the connected IP are re-checked |
| `RENDER_JS` | `never` | `auto` renders a page in headless Chromium when the static HTML has little text or is a SPA shell; `always` renders every page. See [JavaScript rendering](#javascript-rendering) |
| `RENDER_JS_TIMEOUT_SECONDS` / `RENDER_JS_MAX_CONCURRENCY` / `RENDER_JS_MAX_REQUESTS` | `20` / `2` / `150` | Per page deadline, simultaneous browser pages, subrequests per page |
| `RENDER_JS_SETTLE_MS` / `RENDER_JS_MIN_CHARS` / `RENDER_JS_BROWSER_PATH` | `1500` / `500` / – | Wait for network idle; `auto` threshold; optional Chromium/Chrome binary |
| `CRAWL_RESPECT_ROBOTS` | `true` | Refuse pages that the site's robots.txt disallows for `CRAWL_USER_AGENT` |
| `CRAWL_USER_AGENT` | `KnowledgeForge/2 (+repo URL)` | |
| `YOUTUBE_LANGUAGES` | `en,en-US,en-GB` | Transcript language preference |
| `YOUTUBE_METADATA_FALLBACK` | `false` | When a video has no transcript, ask Gemini to describe it (may be inaccurate) |
| `PDF_OCR_MIN_CHARS` | `100` | Below this much extracted text a PDF is sent to Gemini for OCR |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per client IP on LLM-backed endpoints. Shared with Redis. `0` disables |
| `TRUSTED_PROXIES` | `0` | Number of reverse proxies whose `X-Forwarded-*` headers to trust |
| `FAISS_NPROBE` / `QDRANT_TIMEOUT_SECONDS` | `16` / `30` | |
| `HOST` / `PORT` / `DEBUG` | `127.0.0.1` / `5000` / `false` | Dev server only |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | `LOG_FORMAT=json` for structured logs; secrets are redacted |
| `GUNICORN_WORKERS` / `GUNICORN_TIMEOUT` | `1` (`2` with Qdrant) / `180` | More than one worker requires `VECTOR_STORE=qdrant` |
| `GUNICORN_GRACEFUL_TIMEOUT` / `GUNICORN_KEEPALIVE` | `30` / `5` | |

## JavaScript rendering

Single-page apps and lazy-loaded pages can be crawled through a headless Chromium. It is optional and off by default.

```bash
pip install -r requirements-js.txt          # or: pip install ".[js]"
playwright install --with-deps chromium
RENDER_JS=auto python app.py
```

- With `RENDER_JS=auto` the crawler fetches the static HTML first and renders only when it has little text (`RENDER_JS_MIN_CHARS`) or looks like an app shell; it keeps whichever text is longer.
- The **Render JavaScript** checkbox in the Link panel turns rendering on or off per URL. It is disabled when the server has `RENDER_JS=never` or the browser is not installed.
- Chromium never touches the network directly. Every request, including redirects, goes through the same SSRF-guarded client as the static crawler, so navigations and subrequests to private or loopback addresses are blocked. Images, media, fonts, WebSockets and service workers are blocked too.
- Pages are capped by `RENDER_JS_TIMEOUT_SECONDS`, `RENDER_JS_MAX_REQUESTS`, `CRAWL_MAX_BYTES` and `RENDER_JS_MAX_CONCURRENCY`.
- If Playwright or Chromium is missing, the request fails with an error that says how to install them, and `auto` falls back to the static text when there is enough of it.
- Docker: `docker build --build-arg INSTALL_JS=true -f dockerfile .` bakes Chromium into the image (about 400 MB larger). The default image does not include it.

## Tests and lint

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q                 # offline: Gemini and the network are mocked
pytest -m network         # optional live checks (needs internet)
```

CI (`.github/workflows/ci.yml`) runs ruff and then pytest on Python 3.10, 3.11 and 3.12, a JavaScript-rendering job with real Chromium, and finally a Docker build.

## Limitations

- Model providers are Gemini and Ollama. The local path is tested against a mocked Ollama API, and answer quality depends on the local model you pick.
- The `local` store keeps everything in one process, so use `qdrant` (plus `REDIS_URL`) when running several gunicorn workers.
- There is no authentication or multi-tenancy. Every visitor shares one knowledge base.
- Learn progress is keyed by a browser-stored id, not an account, and study-order edits apply to everyone sharing the knowledge base.
- YouTube ingestion depends on public transcripts, and some videos have none or are blocked by region or bot checks.
- JavaScript rendering is opt-in (`RENDER_JS`) and needs Playwright plus Chromium; without it, JavaScript-rendered pages may yield little text.
- Retrieval quality has not been formally benchmarked.
- Without a working Redis connection, rate limits apply per worker process.

## Roadmap

- Add per-user workspaces and authentication.
- Run ingestion as background jobs with progress reporting.
- More providers: an OpenAI-compatible endpoint (vLLM, llama.cpp server, LM Studio).
- Import Anki decks (`.apkg`) and Markdown vaults as graph nodes, and an MCP server so other local tools can query the graph and update mastery.
- Exam mode: timed blocks and long-answer practice with rubric feedback.
- Daily digest delivered outside the app (email or notification), not only at the top of the Learn tab.
- Incremental graph updates when sources are added, instead of rebuilding.
- Add a retrieval evaluation harness.

## Evaluate retrieval

Run `python -m scripts.eval_retrieval cases.jsonl --k 5` from the repository root after
ingesting the documents into the configured knowledge base. The script uses the same
vector store and hybrid search as the app. The default query embedder requires a Gemini
API key. Set `RERANK=false` before running the script to measure retrieval before model
reranking. Use the same settings and corpus when comparing retrieval changes.

Each JSONL row has a `question` and either an `expected_source` (the exact source string
stored by the app) or an `expected_chunk_id`. When both are present, the same result
must match both. For example:

```json
{"question":"How do I reset my password?","expected_source":"account-guide"}
```

The output is one JSON object with the number of cases, the cutoff `k`, and two scores.
`recall_at_k` is the fraction of cases with their expected match in the first `k` chunks.
`mrr_at_k` averages the reciprocal rank of the first match over all cases, with misses
counting as zero. A source-level match counts at most once per question even when
several chunks come from that source.

## Contributing / Help wanted

The most useful contributions don't need deep knowledge of the code:

- **Domain packs.** Write a pack for a subject you know (a syllabus, an exam, a field) and open a PR.
- **Graph fixes.** Export a pack, correct its study order, and share it back.
- **Teaching styles and evaluation.** Better lesson prompts, rubrics and checks of how well students actually learn.

Look for issues labelled `good first issue` and `help wanted`.

Contributions are welcome, from typo fixes to new ingestion sources. Starter tasks with acceptance criteria are labelled
[good first issue](https://github.com/nisaral/Knowledge_forge/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and
[help wanted](https://github.com/nisaral/Knowledge_forge/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
The test suite runs offline (Gemini and the network are mocked), so you do not need an API key to contribute.
See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE).


> **Testing status:** see [docs/TESTING.md](docs/TESTING.md). In the live run with a real Gemini key, the embeddings were real. Every generation call was rate-limited (HTTP 429), so the storyboard, flashcard and graph screenshots in `docs/e2e/` show the built-in text fallback, not model output.
