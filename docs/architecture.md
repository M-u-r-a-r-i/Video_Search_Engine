# Current architecture

VideoRAG is a local FastAPI application with a plain JavaScript frontend.
It retrieves video excerpts and timestamps; it does not generate LLM answers.

## Package responsibilities

| Package | Responsibility |
| --- | --- |
| `videorag.cli` | Parse startup options, warm models, launch the server |
| `videorag.config` | Resolve runtime paths relative to the repository |
| `videorag.api` | HTTP validation, responses, playback, static assets |
| `videorag.services` | Coordinate background indexing and report progress |
| `videorag.media` | Extract audio, transcribe speech, analyze frames |
| `videorag.search` | Prepare embeddings, rank passages, and choose timestamps |
| `videorag.storage` | Own SQLite schema, transactions, reads, writes, and caches |
| `web/js` | Router, HTTP client, preferences, views, and result components |

HTTP endpoints call the processing service and search store. The processing
service coordinates media analysis and indexing. Media code does not depend on
the API. The search store lazily uses visual text embeddings for image queries.
FFmpeg discovery and processing errors live in `media/tools.py`. Search models
load lazily in `search/models.py`; retrieval defaults live in `search/settings.py`.
The storage repository accepts prepared embeddings and never loads ML models.
The search store remains the public indexing and retrieval entry point.

## Entry points

Run from the repository root:

```sh
python run.py
python -m videorag --no-browser
python -m pytest -q
node --experimental-vm-modules --test tests/frontend.test.mjs
python benchmarks/run_benchmark.py path/to/video.mp4 benchmarks/sugars_queries.json
```

Both application entry points use the same CLI. Existing flags remain supported.
The internal `backend.*` modules have moved to `videorag.*`; external scripts
using those internal imports must update them to the paths above.

## Runtime state

The default data directory remains `data/`. Set `VIDEORAG_DATA_DIR` before
starting Python to override it. Existing SQLite databases, uploaded videos,
and thumbnails keep their existing format. Startup adds the durable job table. Browser files remain
in `web/` and continue to be served at `/static`.

Accepted jobs and errors persist in SQLite; embedding caches remain process-local.
The current application is designed for a single server process. FastAPI lifespan starts its worker and drains all
accepted work on shutdown. New jobs are rejected once shutdown begins.
Constructing a JobManager or application does not spawn a thread. Direct service
callers can start on first submission and must call `shutdown()` when finished.
Graceful shutdown can wait for a long indexing job; it does not forcibly cancel
FFmpeg or inference. Interrupted jobs recover from the first incomplete stage;
failed jobs remain visible for an explicit retry. See [operations](operations.md).

## Verification

Tests use temporary databases and substitute ML implementations. They exercise
retrieval logic and HTTP behavior but do not validate real-model accuracy or
browser interaction. Shared fixtures in `tests/conftest.py` isolate SQLite and
clear caches before and after each test; helpers no longer import test modules.
The Node checks validate ES module linking, HTTP response handling, and navigation
state without adding npm dependencies. Node is optional for running the app.
The benchmark runner evaluates real models separately.

## Historical documentation

The root files `documentation.md`, `project_explanation.txt`, and
`PROJECT_DEEP_DIVE.md` describe an earlier Streamlit/ChromaDB implementation.
Treat them as historical material, not current setup or architecture guidance.
The README and this document describe the current code.

## Frontend boundaries

`web/app.js` only bootstraps routing and keyboard shortcuts. `js/router.js`
selects views. `js/navigation.js` owns the current view token and URL helpers;
views request a refresh through a registered callback rather than importing the
router, avoiding circular imports. `js/views/library.js` owns uploads and library
polling. `js/views/lecture.js` owns playback, search, and visual-index polling.
Shared DOM rendering, HTTP handling, preferences, and result components live in
separate modules. The browser still loads native modules with no build step.
