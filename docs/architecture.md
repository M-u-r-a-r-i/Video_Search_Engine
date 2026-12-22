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
| `videorag.search` | Persist indexes and retrieve relevant timestamps |
| `web` | Library, upload, playback, and search interface |

HTTP endpoints call the processing service and search store. The processing
service coordinates media analysis and indexing. Media code does not depend on
the API. The search store lazily uses visual text embeddings for image queries.
FFmpeg discovery currently lives in `media/audio.py` and is shared by visual
processing; extracting a shared media utility is a later cleanup.

## Entry points

Run from the repository root:

```sh
python run.py
python -m videorag --no-browser
python -m pytest -q
python benchmarks/run_benchmark.py path/to/video.mp4 benchmarks/sugars_queries.json
```

Both application entry points use the same CLI. Existing flags remain supported.
The internal `backend.*` modules have moved to `videorag.*`; external scripts
using those internal imports must update them to the paths above.

## Runtime state

The default data directory remains `data/`. Set `VIDEORAG_DATA_DIR` before
starting Python to override it. Existing SQLite databases, uploaded videos,
and thumbnails require no migration for the package move. Browser files remain
in `web/` and continue to be served at `/static`.

Jobs and embedding caches are process-local. The current application is designed
for a single server process. Restart recovery and worker lifecycle improvements
are separate changes, not part of the package reorganization.

## Verification

Tests use temporary databases and substitute ML implementations. They exercise
retrieval logic and HTTP behavior but do not validate real-model accuracy or
browser interaction. The benchmark runner evaluates real models separately.

## Historical documentation

The root files `documentation.md`, `project_explanation.txt`, and
`PROJECT_DEEP_DIVE.md` describe an earlier Streamlit/ChromaDB implementation.
Treat them as historical material, not current setup or architecture guidance.
The README and this document describe the current code.
