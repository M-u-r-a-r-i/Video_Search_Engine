# Running and maintaining VideoRAG

## Install sets

The default command is unchanged:

```sh
python -m pip install -r requirements.txt
```

`requirements.txt` includes `requirements-core.txt` and
`requirements-visual.txt`. Speech-only installations may install the core file;
install the visual file before enabling slide and picture search. Model weights
are downloaded on first use and cached separately from the project library.

Development tools are in `requirements-dev.txt`. The optional
`constraints-tested.txt` records the otherwise unpinned direct dependencies from
the Python 3.14 environment used for this restructuring:

```sh
python -m pip install -r requirements-dev.txt -c constraints-tested.txt
python -m pip check
```

These constraints are not a transitive lock and are not intended for every Python
version. No package upgrades or environment removals were performed during the
restructuring. The existing environment reports an OpenTelemetry mismatch:
SDK 1.39.1 and semantic-conventions 0.60b1 require API 1.39.1, but API 1.45.2 is
installed. These packages are not direct VideoRAG dependencies. Use a separate
clean virtual environment to validate the declared dependency set before deciding
whether to remove or reconcile packages left over from other software.

The installed Starlette test client supports the declared `httpx` dependency but
emits a deprecation warning. That warning remains; switching test-client packages
was not bundled with the application refactor.

## Data and recovery

Set `VIDEORAG_DATA_DIR` before launching the process to change the library
location. Run one server process per data directory. Multiple workers or server
instances sharing a library are not supported.

The database now creates an additional `processing_jobs` table automatically.
Existing transcript, embedding, video, and frame tables keep their format.
Accepted jobs are saved before the worker receives them. On startup:

- Queued or interrupted jobs resume in submission order.
- Completed speech and visual indexes are reused; incomplete stages restart.
- Missing source files become visible errors instead of silently disappearing.
- Failed jobs remain visible without repeated automatic retries.
- Successful jobs leave the queue table; their indexes remain in the library.

Re-upload a failed video to retry speech processing. For a visual failure on an
indexed lecture, use **Try again** in the visual-search panel. An added visual
request is retained even while speech is processing. Videos without an audio
track can still receive a visual index.

Jobs interrupted before this release have no durable record. Re-upload those
files to enqueue them. A browser upload interrupted before acceptance must also
be retried; recovery does not resume a partially transmitted request body.
Old `.upload-*` staging files are not automatically deleted.

Normal shutdown drains accepted work and can take as long as the remaining
indexing jobs. A forced stop may restart an incomplete stage on the next launch.
There is no per-job cancellation or hard inference timeout.

## File lifecycle

Identical uploads reuse a single file even when their names or extensions differ.
Upload finalization, visual requests, and deletion are serialized within the
server. Re-uploading an indexed video whose file is missing restores playback
without rebuilding its index. Removing a lecture also removes legacy copies
with the same content ID and a supported video extension in `data/videos`.

Back up the entire data directory while the server is stopped. It contains the
database, videos, and frame thumbnails needed to restore the library together.
The project remains a local application; its default listener is `127.0.0.1`.

## Verification

```sh
python -m pytest -q
node --experimental-vm-modules --test tests/frontend.test.mjs
```

The Python suite uses isolated databases and model doubles. Node is needed only
for the optional frontend module tests. These checks do not replace real-model
accuracy measurements or an interactive browser smoke test.
