import threading

import pytest
from fastapi.testclient import TestClient

from videorag.api.application import create_app
from videorag.services.jobs import JobManager


def test_shutdown_drains_accepted_work_and_rejects_new_jobs():
    started, release = threading.Event(), threading.Event()
    processed = []

    def pipeline(video_id, *args, **kwargs):
        started.set()
        assert release.wait(5)
        processed.append(video_id)

    jobs = JobManager(pipeline)
    try:
        assert jobs._thread is None
        jobs.submit("first", "unused", "first")
        assert started.wait(2)
        jobs.submit("second", "unused", "second")
        assert not jobs.shutdown(timeout=0)
        with pytest.raises(RuntimeError, match="closed"):
            jobs.submit("late", "unused", "late")
        release.set()
        assert jobs.shutdown(timeout=5)
        assert processed == ["first", "second"]
        assert jobs.get("second")["status"] == "ready"
        assert jobs.wait_idle()
        assert jobs.shutdown(timeout=0)
    finally:
        release.set()
        jobs.shutdown(timeout=5)


def test_application_owns_worker_lifetime():
    jobs = JobManager(lambda *args, **kwargs: None)
    app = create_app(jobs)
    assert jobs._thread is None
    with TestClient(app):
        assert jobs._thread.is_alive()
    assert not jobs._thread.is_alive()


def test_failed_job_does_not_prevent_next_job_or_shutdown():
    def pipeline(video_id, *args, **kwargs):
        if video_id == "bad":
            raise ValueError("failure")

    jobs = JobManager(pipeline)
    jobs.submit("bad", "unused", "bad")
    jobs.submit("good", "unused", "good")
    assert jobs.shutdown(timeout=5)
    assert jobs.get("bad")["status"] == "error"
    assert jobs.get("good")["status"] == "ready"
