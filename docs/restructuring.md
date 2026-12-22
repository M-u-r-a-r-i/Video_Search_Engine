# Restructuring phases

Each phase ends with a review checkpoint. The user owns commits and pushes.
No automated commits, pushes, or co-author metadata are part of this work.

## Phase 1: Package boundaries — complete

- Move application code into `videorag` with API, services, media, and search packages.
- Keep `python run.py` and add `python -m videorag`.
- Update tests, benchmarks, and current architecture documentation.
- Preserve HTTP routes, runtime data paths, schema, and retrieval behavior.
- Verify the test suite and entry points before the review checkpoint.

## Phase 2: Backend responsibilities — complete

- Separate database access and index persistence from retrieval ranking.
- Centralize shared media utilities and settings.
- Introduce lifecycle ownership for the background worker.
- Add focused regression tests when behavior changes are needed.

## Phase 3: Frontend and test organization — complete (browser check limited)

- Split browser code into routing, API, views, and reusable UI helpers.
- Centralize shared test fixtures instead of importing one test module from another.
- Validate navigation and HTTP module contracts, asset delivery, and API upload,
  playback-range, and search flows. A live-browser smoke check was attempted but
  the verification browser timed out reaching the local fixture server; interactive
  browser validation remains a review-checkpoint limitation.

## Phase 4: Operational consistency — complete

- Mark historical guides and add current operations, documentation-index, and benchmarking guides.
- Split core/visual dependency manifests while preserving the default install set;
  record optional tested constraints without modifying installed packages.
- Persist accepted jobs, resume incomplete stages, retain errors, and handle visual upgrades.
- Serialize file lifecycle mutations; reuse duplicate extensions and restore missing playback.
- Support audio-free visual indexing and clean empty frame-extraction work directories.
- Correct benchmark denominators, missing-anchor accounting, and bounded video reads.
- Preserve shared-link timestamps and ignore stale search responses.

Later phases should remain reviewable independently. Their exact scope can be
adjusted after each checkpoint.

## Phase 2–3 verification checkpoint

- 53 Python tests passed, including worker lifecycle, real transaction rollback,
  cache invalidation, and static module delivery.
- 3 Node module tests passed: import/export linking, API responses, and navigation state.
- Python application and benchmark help entry points passed.
- JavaScript syntax and Git whitespace checks passed.
- Existing Starlette test-client deprecation warning remains. Node emits its
  expected experimental VM-module warning for the optional frontend tests.
- No real-model accuracy benchmark or live browser interaction was completed.

## Phase 4 verification checkpoint

- 67 Python tests and 3 Node module tests passed.
- JavaScript syntax, Git whitespace, and declared dependency-version checks passed.
- The existing two-video library was checked read-only; SQLite integrity was OK.
- A pre-existing OpenTelemetry conflict remains in the local environment and is
  documented in operations.md; no installed packages were changed.
- The Starlette test-client deprecation and Node VM-module experimental warnings remain.
- No fresh real-model benchmark or interactive browser smoke test was completed.

All four planned implementation phases are complete. Changes remain local for
user review, commit, and push. The validation limits above are not claims of
production readiness or freshly measured search accuracy.
