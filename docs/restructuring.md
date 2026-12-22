# Restructuring phases

Each phase ends with a review checkpoint. The user owns commits and pushes.
No automated commits, pushes, or co-author metadata are part of this work.

## Phase 1: Package boundaries

- Move application code into `videorag` with API, services, media, and search packages.
- Keep `python run.py` and add `python -m videorag`.
- Update tests, benchmarks, and current architecture documentation.
- Preserve HTTP routes, runtime data paths, schema, and retrieval behavior.
- Verify the test suite and entry points before the review checkpoint.

## Phase 2: Backend responsibilities

- Separate database access and index persistence from retrieval ranking.
- Centralize shared media utilities and settings.
- Introduce lifecycle ownership for the background worker.
- Add focused regression tests when behavior changes are needed.

## Phase 3: Frontend and test organization

- Split browser code into routing, API, views, and reusable UI helpers.
- Centralize shared test fixtures instead of importing one test module from another.
- Validate navigation, upload, playback, and search flows.

## Phase 4: Operational consistency

- Reconcile historical documentation and dependency configuration.
- Address recovery, duplicate-file cleanup, and visual-request lifecycle defects.
- Correct benchmark accounting and document reproducible evaluation steps.

Later phases should remain reviewable independently. Their exact scope can be
adjusted after each checkpoint.
