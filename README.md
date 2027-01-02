# KnowledgeForge

**An open-source, local-first research workbench.** Point it at papers, pages, transcripts and notes. It
extracts what each source claims as quads, resolves which mentions are the same entity, and uses Bayesian truth
discovery to say how likely each claim is and how far to trust each source. The graph is yours to inspect,
export, share and query from your own tools (including over MCP). The original [tutor](#how-the-tutor-works)
(study plans, lessons, spaced review, calm mode) is still here and reads the same graph.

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
| Conflicting sources | Blended into one answer | Flagged, with a probability for each value and the sources behind it |
| Claims | Fluent, unverifiable | Each one has a probability, its sources and short quotes, and you can export the lot |

KnowledgeForge is a small FastAPI app for retrieval-augmented learning. You add sources (web pages, YouTube
transcripts, pasted text, PDFs, Markdown, Anki decks, audio, video and images), then chat with them and get cited
answers. It can also produce summaries, flashcards, quizzes, Mermaid flowcharts, entity lists and topic
clusters. Gemini handles embeddings and generation by default; set `LLM_PROVIDER=ollama` to run everything
on local models instead, with no key and nothing leaving your machine, or `LLM_PROVIDER=openai_compat`, `groq` or
`mistral` to use an OpenAI-compatible API.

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

## Research workbench (experimental)

```
sources -> extractor -> quads -> entity resolution -> truth discovery -> claims with probabilities
(pdf, web,   pattern |    (s, p, o +    explainable merges    Accu-style Bayesian       evidence, disputes,
 arXiv, ...)  NER | LLM    source, quote,                       fusion, source             communities, search,
                           time, negation)                      reliability                export, MCP
```

| Stage | What it does | Where |
|---|---|---|
| Extractors | `pattern` (no model), `llm` (Gemini or Ollama), `ner` (a small local entity model such as GLiNER on CPU, relations from the words between mentions), `hybrid` (cheap first, stronger only where the first found nothing). **Bring your own:** pass any `predictor(text, labels)` or publish an entry point in the `knowledge_forge.extractors` group. | `research/extractors.py` |
| Entity resolution | Blocks on rare tokens, scores names (acronyms, initials, containment, spelling), adds shared-context evidence, refuses cross-type merges, and reports ambiguous names instead of guessing. Every merge keeps its score and reason. | `research/resolve.py` |
| Truth discovery | Accu-style Bayesian voting: competing values for one-valued predicates (born in, capital of) split probability; other claims accumulate log-odds from supporters and deniers. Source reliability is re-estimated from the claims it makes, with a Beta prior so a source cannot vouch for itself. | `research/truth.py` |
| Graph analysis | PageRank, communities (label propagation), bridge entities, central-but-shaky entities, and two-level retrieval (entity-local plus community-global) for grounded answers. | `research/analysis.py` |
| Bundles | Export the graph as one portable file (quads, provenance, short quotes, no source text) with a licence field, import it idempotently, and namespace it by prefix. Meant for sharing graphs the way you share code. Also N-Quads export for RDF tools. | `research/bundle.py` |
| arXiv & OpenAlex | Search or **bulk-harvest** up to 100 papers for a topic from arXiv (3s rate-limited) and OpenAlex (peer-reviewed venues + citation counts), plus **literature synthesis** (replicated claims, single-source claims, untested method–dataset gaps). | `research/arxiv.py`, `research/analysis.py` |
| Section parser | Section-aware text & PDF splitting (with PyMuPDF table extraction, Unicode/numbered equation detection, and character offsets), Schwartz-Hearst abbreviation pairing (`natural language understanding (NLU)`), and paper self-reference resolution. Wired into PDF ingestion and `workbench.py`. | `research/parser.py`, `ingestion.py` |
| Research UI | **Research** tab for arXiv search/add, extractor selection, interactive SVG claim graph with clickable entity dossiers, Bayesian modelling (source reliability, numeric meta-analysis $I^2$ pooling, EIG reading queue), and **Neo4j Cypher** / N-Quads exports. | `templates/index.html`, `static/research.js` |
| Pluggable LLMs & Zero-Key Mode | Supports `gemini`, `ollama`, `groq`, `mistral`, and any `openai_compat` endpoint (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`). Works with **no API key** via BM25-only ingestion + `pattern` / table extraction. | `config.py`, `llm.py`, `knowledge_base.py` |
| E2E Benchmark | Single-command CPU benchmark harness (`python -m benchmarks.e2e.run`) over a seed gold set (`gold_v0.jsonl`) and downloadable ~32-source corpus (`fetch_corpus.py`). | `benchmarks/e2e/` |
| MCP server | `python -m knowledge_forge.mcp_server` exposes search, extract, contested claims, entity dossiers, retrieval, links between entities and a graph overview to Claude, Cursor or any MCP client (`pip install mcp`). | `mcp_server.py` |

API: `/api/research/{extract, extractors, analyze, graph, ask, entity, path, export, bundle/export, bundle/import, arxiv/search, arxiv/add, clear}` (`export` supports `format="nquads"` and `format="cypher"` for Neo4j).

**What to trust & current status.** Probabilities rank what to check first; they are not ground truth. Extraction quality bounds
everything after it (on `benchmarks/e2e/gold_v0.jsonl`, the `pattern` baseline extracts 0 quads on scientific text, motivating our upcoming CPU-friendly `forge-extract` model), sources are treated as independent (copying
is only partly handled), and the Research UI tab is a POC. Want to help build M1–M5 (`forge-extract`, FAISS resolution, numeric pooling, tutor bridge)? See [Fresh Contributor Issues](docs/CONTRIBUTOR_ISSUES.md).

## Legacy tools (still available)

KnowledgeForge started as a tutor. Everything below still works, unchanged, on the same sources and graph.
They are maintained, but new work goes into the research workbench above.

| Tool | Where |
|---|---|
| **Learn:** a planned 20-45 minute study block, short cited lessons, mastery tracking (BKT), spaced review (SM-2) | Learn tab, `/api/learn/*` |
| **Calm mode:** at most three items, no streaks, interest-first, break prompts, graph-aware root-cause hints | Learn tab |
| **Chat:** grounded answers with `[n]` citations, streaming, per-source scope | Chat tab |
| **Study tools:** summary, quiz, flashcards (Anki export), flowcharts and mind maps, storyboard, study plan | Studio tabs |
| **Concept graph:** entity and relation graph, glossary, timeline, "connect the dots", related sources | Graph tab, `/api/graph` |
| **Domain packs:** installable curricula (statistics, linear algebra, ML, UPSC polity, paper reading) | `packs/` |
| **Anki import:** study from an `.apkg` deck | File upload |

## Features

- **Learn (proactive tutor):** instead of waiting for a question, the Learn tab plans your next 20–45 minute block. It builds a prerequisite order over the concepts in your sources, tracks how well you know each one, and picks due reviews first, then gaps under topics you keep missing, then new topics once what they build on is in place. Each lesson is short on purpose (a goal, an explanation capped at 60–120 words with `[n]` citations, one example and three questions). "Go deeper" gives a longer version only when you ask. See [How the tutor works](#how-the-tutor-works).
- **Open by default:** the prerequisite graph, the planner's rules and choices, and your learner data are all visible and exportable: progress as JSON, the graph as JSON or GraphML (Gephi, yEd, Cytoscape, networkx), cards for Anki, and the whole knowledge base as a domain pack someone else can import.
- **Local models:** `LLM_PROVIDER=ollama` moves generation and embeddings to an Ollama server, so chat, the graph and the Learn loop run offline once your sources are in.
- **OpenAI-compatible APIs:** `LLM_PROVIDER=openai_compat` (or `groq`, `mistral`) sends generation, streamed chat and, optionally, embeddings to OpenAI, Groq, Mistral or any server that speaks the same API (vLLM, LM Studio, llama.cpp server, Ollama's `/v1`). See [OpenAI-compatible APIs](#openai-compatible-apis).
- **Ingestion:** web pages (SSRF-guarded, re-checked on every redirect), YouTube transcripts, text, `.txt`/`.md`, PDFs (PyMuPDF, with a Gemini fallback for scanned files), and audio, video and images (Gemini file API; not available with `ollama`, and with the OpenAI-compatible providers only when `GEMINI_API_KEY` is also set).
- **Hybrid retrieval:** BM25 and dense (FAISS or Qdrant) scores are fused with weights. An optional Gemini re-rank step follows. Chunks are deduplicated by content hash.
- **Grounded chat:** answers carry `[n]` citations that link to source snippets. Multi-turn history is stored in the browser (localStorage), and you can scope a chat to a single source.
- **Study tools:** summary; a scored multiple-choice quiz with explanations and review (`mock_test` is an alias); a flip-card flashcard deck with progress, shuffle and keyboard control; Mermaid flowcharts and mind maps with zoom, pan, fit, and SVG/PNG export; storyboard; study plan; entity extraction and topic clustering (k-means plot).
  After generating flashcards, choose **Export to Anki** to save all questions and answers as a tab-separated text file. Open it with **File → Import** in Anki. Shuffling or marking cards as known does not change the export.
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
| `knowledge_forge/llm.py`, `prompts.py` | Model calls on the configured provider with retries, and prompt templates |
| `knowledge_forge/learning.py` | Prerequisite path, learner model (BKT + SM-2), session planner, lessons and grading |
| `knowledge_forge/exports.py` | Concept graph as JSON/GraphML and Anki cards |
| `knowledge_forge/packs.py` | Domain packs: validate, list, install, export and import |
| `knowledge_forge/belief.py` | Bayesian reasoning over the prerequisite graph: evidence spreading, root cause of a miss, probes, calm mode |
| `knowledge_forge/anki_import.py` | Reads an Anki `.apkg` deck into plain study text |
| `knowledge_forge/research/` | Research workbench: extractors, entity resolution, truth discovery, graph analysis, bundles, arXiv |
| `knowledge_forge/mcp_server.py` | MCP server over the workbench |
| `knowledge_forge/ollama.py` | Local generation and embeddings through Ollama (`LLM_PROVIDER=ollama`) |
| `knowledge_forge/openai_compat.py` | Generation, streaming and embeddings through any OpenAI-compatible API (`LLM_PROVIDER=openai_compat`, `groq`, `mistral`) |

## How the tutor works
*(The tutor is the original app, kept as a study mode on the same graph.)*


1. **Study path.** The knowledge graph's concepts (dates are skipped) are sent to the model, which lists the direct prerequisites of each one. Names it invents are dropped, cycles are broken, and the result is a topological order. Without the model, edge labels such as "is based on", "requires" or "enables" give the order.
2. **Learner model.** Each answer updates that concept's mastery with Bayesian Knowledge Tracing; a lucky guess on a 4-option question counts for less than a correct written answer. Finishing a lesson schedules the next review with SM-2. Progress is one JSON file per learner under `DATA_DIR/learners/`, keyed by an id the browser keeps in localStorage. There are no accounts, so anyone with that id can see or reset the progress.
3. **Planner.** `POST /api/learn/plan` returns at most five items that fit the time budget: due reviews (5 min), "fill a gap" items for a weak prerequisite under a concept you've missed twice (8 min), then new concepts whose prerequisites are at 60% mastery or more (10 min).
4. **Lessons and grading.** Lessons are generated from the six passages that best match the concept. Multiple-choice answers are checked exactly. Written answers get a score from 0 to 1 and a list of the specific points they left out; those points are remembered, so a later "fill a gap" item can say what you missed last time. Without the model, a key-point overlap check grades instead. If the model fails, lessons are built from the source sentences and marked as such.
5. **Teach it back.** In this style the lesson ends with one prompt: explain the concept as if teaching a friend. The explanation is graded against key points taken from the lesson and its sources.
6. **The graph is visible and editable.** Each lesson shows what comes before and after it, two links deep, with your mastery of each, the graph relation behind each link (for example "is based on", and how many passages state it) and who made the link: the model, the graph's own labels, or you. Every plan item has a "Why this order?" panel (its position, what it builds on and how well you know those, and how many later concepts it unblocks). "What do I need before…" walks the prerequisite links back from any concept. If the order is wrong, remove a link or add one from the lesson; edits are stored in `DATA_DIR/study_edges.json`, apply to everyone using the knowledge base, and survive graph rebuilds because they match concepts by name.

7. **Decisions are logged.** Each plan comes with "How this block was chosen": how many concepts were mastered, ready, blocked or due, where the study order came from, the rules applied with their thresholds, what is waiting on which prerequisite, and what was ready but did not fit. The last 30 plans are kept in your learner file and included in the progress export.
8. **Conflicts are surfaced, not blended.** When two retrieved passages contradict each other, the lesson says so in a "Your sources disagree" note that cites both, instead of merging them into one claim. Every question has to be answered before a lesson counts as done.

9. **Evidence flows along the graph.** Plain tracing treats concepts as independent. Here a correct answer also raises belief in what the concept rests on (weaker per hop, 60% per step), and a miss is traced to its most likely root: the probability that concept *r* is the first broken link is proportional to P(*r* unknown) times P(everything *r* rests on is known), normalised over the concept and its prerequisites. After a miss the lesson says "Most likely gap: X (n%)", and only the blamed prerequisites lose belief. Belief that came from inference alone is capped at 80%, so it can unlock the next step but never certify mastery; only an answer on that concept can. `POST /api/learn/probe` ranks the concepts where one answer would teach the model most (uncertain, deep, little evidence so far).
10. **Placement quiz.** "Find my level" in the Learn tab asks the top probe, updates the beliefs with the answer, ranks again, and asks each concept at most once. It prefers questions with a written answer, because a lucky guess on a 4-option question would misplace you. It ends after 5 questions, or as soon as no concept left has a probe score of 0.3 or more (`PLACEMENT_STOP` in `belief.py`). A concept without any evidence scores at least 0.72, so the quiz only ends early when the answers so far have settled the rest. On a large graph 5 questions give a starting point, not a full map: the plan and the lessons refine it.
11. **Calm mode (opt-in).** Tick "Calm mode" in the Learn tab for smaller, predictable blocks: due reviews, then one gap, then at most one new concept, three items at most, no streak counter. Optional interests (for example "trains") put matching concepts first among those that are ready. A small two-state filter reads recent accuracy and, when the browser sends it, answer time against your own median; if it looks like too much, the next block shrinks to two items and the lesson suggests a break. It never scores, times or ranks you. This is designed from practitioner guidance for ADHD and autistic learners (predictable structure, chunking, low extraneous load); it is **not** a clinical tool and its benefit has not been measured. [Issue #15](https://github.com/nisaral/Knowledge_forge/issues/15) is the way to find out.

Endpoints (all documented at `/docs`): `POST /api/learn/plan`, `/lesson`, `/answer`, `/complete`, `/progress`, `/before`, `/probe`, `/placement`, `/profile`, `/export`, `/graph-export`, `/anki` and `/reset`; `GET`/`POST /api/learn/edges`; `GET /api/packs`, `POST /api/packs/install`, `/api/packs/import` and `/api/packs/export`.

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

## OpenAI-compatible APIs

`LLM_PROVIDER=openai_compat` sends chat and generation to `OPENAI_BASE_URL` through `/chat/completions`. That works
with OpenAI and with servers that copy its API: vLLM, LM Studio, llama.cpp server, or Ollama's `/v1` endpoint.
`LLM_PROVIDER=openai` is accepted as an alias. `groq` and `mistral` are presets with their own base URL, default
model and key variable:

| Provider | Default `OPENAI_BASE_URL` | Default `OPENAI_MODEL` | Key |
|---|---|---|---|
| `openai_compat` | `https://api.openai.com/v1` | `gpt-4o-mini` | `OPENAI_API_KEY`; not needed when `OPENAI_BASE_URL` points at another server, e.g. a local one |
| `groq` | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | `OPENAI_API_KEY` or `GROQ_API_KEY` |
| `mistral` | `https://api.mistral.ai/v1` | `mistral-small-latest` | `OPENAI_API_KEY` or `MISTRAL_API_KEY` |

The key is sent only as a bearer token. Chat answers are streamed as they are generated.

```bash
# OpenAI, with OpenAI embeddings
LLM_PROVIDER=openai_compat OPENAI_API_KEY=sk-... \
  OPENAI_EMBED_MODEL=text-embedding-3-small EMBED_DIM=1536 python app.py

# Groq (no embeddings endpoint: retrieval is BM25 only, or uses Gemini if GEMINI_API_KEY is set)
LLM_PROVIDER=groq GROQ_API_KEY=gsk_... python app.py

# A local server, e.g. Ollama's OpenAI-compatible endpoint (no key)
LLM_PROVIDER=openai_compat OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=qwen2.5:7b \
  OPENAI_EMBED_MODEL=nomic-embed-text python app.py
```

With Docker Compose, export the same variables before `docker compose up`. Compose passes the `OPENAI_*`,
`GROQ_API_KEY` and `MISTRAL_API_KEY` variables, `EMBED_DIM` (default `768`), `LLM_TEMPERATURE` (default `0.3`) and
`QDRANT_COLLECTION` (default `knowledge_forge`) through to the app.

**Embeddings.** Set `OPENAI_EMBED_MODEL` to embed through the provider's `/embeddings` endpoint, for example
`text-embedding-3-small` (OpenAI), `mistral-embed` (Mistral, `EMBED_DIM=1024`) or `nomic-embed-text` (Ollama).
Groq has no embeddings endpoint. Without `OPENAI_EMBED_MODEL`, embeddings use Gemini when `GEMINI_API_KEY` is set;
otherwise the app runs in zero-key mode and retrieval is BM25 (keyword) only.

**When data is sent to Google.** With an OpenAI-compatible provider, Gemini is used only if `GEMINI_API_KEY` is set,
and then only for:
- embeddings, when `OPENAI_EMBED_MODEL` is empty: the text of your sources and your questions;
- audio, video, image and scanned-PDF ingestion: those files (without `GEMINI_API_KEY` they are refused).

Leave `GEMINI_API_KEY` unset to keep everything on the OpenAI-compatible server.

**Embedding models and re-indexing.** `EMBED_DIM` must equal the size of the vectors your embedding model returns,
for example 1536 for `text-embedding-3-small`, 3072 for `text-embedding-3-large` and 768 for `nomic-embed-text`.
The app does not ask the server to shorten vectors (not every server supports it). A mismatch stops with a
message naming the right value. The chosen model must be an embedding model; a chat model on `/embeddings` fails.

Vectors from different embedding models can't be compared, so a knowledge base built with one model can't be
searched with another. When you change `LLM_PROVIDER`, `OPENAI_EMBED_MODEL` or `EMBED_DIM`, point the app at a new,
empty store and re-add your sources there. Your old store is left untouched, and you can switch back to it later:

1. Pick a new store. With Qdrant (as in Docker Compose), set a new collection name, e.g.
   `QDRANT_COLLECTION=knowledge_forge_openai_1536`; the app creates it on first use. With the local FAISS store
   (`VECTOR_STORE=local`), set a new `DATA_DIR`. `DATA_DIR` also holds Learn progress and study-order edits: they
   stay in the old directory, and the new one starts without them.
2. Set the new provider, model names and `EMBED_DIM`, then restart the app (`docker compose up -d` recreates the app
   container with the new settings).
3. Re-add your sources (web pages, files, packs). Nothing needs deleting: Docker volumes and the old collection or
   data directory stay as they are.

**Compatibility limits.**
- JSON output (quizzes, flashcards, the graph, the Learn tab) is requested with `response_format: {"type": "json_object"}`.
  OpenAI, vLLM and Ollama accept it. Servers that don't (some support only `json_schema`) answer HTTP 400. Features
  with a text-based fallback then use it; the others show an error.
- `LLM_TEMPERATURE` (default `0.3`) is always sent, and `LLM_MAX_OUTPUT_TOKENS` is sent as `max_tokens` when set.
  Models that accept only their default temperature, such as OpenAI's reasoning models, reject this: set
  `LLM_TEMPERATURE=1` for them and leave `LLM_MAX_OUTPUT_TOKENS` at `0`.
- On Groq, when a model's output fails Groq's JSON-mode check (`json_validate_failed`), the request is sent once
  more without `response_format`. Models whose name contains `gpt-oss` are sent `reasoning_effort: "low"`.
- Calls use `GEMINI_TIMEOUT_SECONDS` as their timeout. Timeouts, broken or incomplete responses, empty answers and
  HTTP errors other than the ones below are retried with backoff (`LLM_MAX_RETRIES`); streamed chat is not retried.
  A 429 is reported as a rate limit and not retried. An unreachable server, an unusable `OPENAI_BASE_URL` and
  401/403/404 stop at once with a message naming the setting to fix. Error messages never include the API key or the
  server's response body.
- `/api/ready` reports the provider and whether a model is configured. It doesn't call the server.

## Setup

Requires Python 3.10–3.12 and a [Gemini API key](https://aistudio.google.com/), [local models](#local-models) or an [OpenAI-compatible API](#openai-compatible-apis).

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
| `GEMINI_API_KEY` | – | Required when `LLM_PROVIDER=gemini` (`GOOGLE_API_KEY` is also accepted). Optional with the OpenAI-compatible providers: see [when data is sent to Google](#openai-compatible-apis) |
| `LLM_PROVIDER` | `gemini` | `gemini`, `ollama` (a local Ollama server), or `openai_compat` (alias `openai`), `groq`, `mistral` (OpenAI-compatible APIs) |
| `OLLAMA_URL` / `OLLAMA_MODEL` / `OLLAMA_EMBED_MODEL` | `http://localhost:11434` / `qwen2.5:7b` / `nomic-embed-text` | Used when `LLM_PROVIDER=ollama` |
| `OPENAI_BASE_URL` / `OPENAI_MODEL` | per provider | See [OpenAI-compatible APIs](#openai-compatible-apis) |
| `OPENAI_API_KEY` / `GROQ_API_KEY` / `MISTRAL_API_KEY` | – | Sent as a bearer token. Optional for `openai_compat` with a custom `OPENAI_BASE_URL` |
| `OPENAI_EMBED_MODEL` | – | Optional. Embeds through the provider's `/embeddings`; when empty, Gemini (if `GEMINI_API_KEY` is set) or BM25 only |
| `GEN_MODEL` / `EMBED_MODEL` | `gemini-3.6-flash` / `models/gemini-embedding-001` | Gemini only |
| `EMBED_DIM` | `768` | Must match the embedding model's vector size; re-add your sources after changing it |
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
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-request timeout for model calls (all providers) |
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

- Model providers are Gemini, Ollama and OpenAI-compatible APIs. The Ollama and OpenAI-compatible paths are tested against mocked HTTP APIs, and answer quality depends on the model you pick.
- The `local` store keeps everything in one process, so use `qdrant` (plus `REDIS_URL`) when running several gunicorn workers.
- There is no authentication or multi-tenancy. Every visitor shares one knowledge base.
- Learn progress is keyed by a browser-stored id, not an account, and study-order edits apply to everyone sharing the knowledge base.
- YouTube ingestion depends on public transcripts, and some videos have none or are blocked by region or bot checks.
- JavaScript rendering is opt-in (`RENDER_JS`) and needs Playwright plus Chromium; without it, JavaScript-rendered pages may yield little text.
- Retrieval quality has not been formally benchmarked.
- The Bayesian parameters (evidence strength, decay, overload filter) are sensible defaults, not fitted to learner data, and calm mode has not been tested with learners.
- Anki import reads `.apkg` decks saved with "Support older Anki versions"; scheduling data and media are ignored.
- Without a working Redis connection, rate limits apply per worker process.

## Roadmap

- Add per-user workspaces and authentication.
- Run ingestion as background jobs with progress reporting.
- Import Markdown vaults as graph nodes, and an MCP server so other local tools can query the graph and update mastery.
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
