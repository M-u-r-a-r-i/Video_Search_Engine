import threading
import time

from videorag.search import store
from videorag.services.jobs import JobManager
from videorag.storage import job_store
from tests.helpers import LECTURE


def interrupted_job(tmp_path, **changes):
    path = tmp_path / "lecture.mp4"
    path.write_bytes(b"video")
    return dict({
        "video_id": "lecture", "path": str(path), "name": "Lecture",
        "status": "processing", "stage": "Transcribing speech", "progress": 0.4,
        "error": None, "submitted_at": time.time(), "audio": True, "visual": True,
    }, **changes)


def test_restart_resumes_interrupted_job(tmp_path):
    job_store.save(interrupted_job(tmp_path))
    calls = []
    jobs = JobManager(lambda *args, **kwargs: calls.append(kwargs))
    jobs.start()
    assert jobs.shutdown(timeout=5)
    assert calls == [{"audio": True, "visual": True}]
    assert job_store.load() == []


def test_restart_skips_completed_speech_stage(tmp_path):
    job = interrupted_job(tmp_path)
    store.index_video("lecture", "Lecture", job["path"], 60, LECTURE)
    job_store.save(job)
    calls = []
    jobs = JobManager(lambda *args, **kwargs: calls.append(kwargs))
    jobs.start()
    assert jobs.shutdown(timeout=5)
    assert calls == [{"audio": False, "visual": True}]


def test_restart_clears_already_completed_intent_without_reprocessing(tmp_path):
    job = interrupted_job(tmp_path)
    store.index_video("lecture", "Lecture", job["path"], 60, LECTURE)
    store.index_frames("lecture", [])
    job_store.save(job)
    calls = []
    jobs = JobManager(lambda *args, **kwargs: calls.append(kwargs))
    jobs.start()
    assert jobs.shutdown(timeout=5)
    assert not calls
    assert job_store.load() == []


def test_missing_file_is_visible_as_error_after_restart(tmp_path):
    job_store.save(interrupted_job(tmp_path, path=str(tmp_path / "missing.mp4")))
    jobs = JobManager(lambda *args, **kwargs: None)
    jobs.start()
    assert jobs.shutdown(timeout=5)
    assert jobs.get("lecture")["status"] == "error"
    assert "missing" in jobs.get("lecture")["error"]
    assert job_store.load()[0]["status"] == "error"


def test_errors_survive_restart_and_forget_removes_durable_state(tmp_path):
    job_store.save(interrupted_job(tmp_path, status="error", error="broken"))
    calls = []
    jobs = JobManager(lambda *args, **kwargs: calls.append(kwargs))
    jobs.start()
    assert jobs.get("lecture")["error"] == "broken"
    assert not calls
    jobs.forget("lecture")
    assert jobs.shutdown(timeout=5)
    assert job_store.load() == []


def test_visual_upgrade_during_speech_is_persisted_and_processed():
    started, release = threading.Event(), threading.Event()
    calls = []

    def pipeline(*args, **kwargs):
        calls.append(kwargs)
        if kwargs["audio"]:
            started.set()
            assert release.wait(5)

    jobs = JobManager(pipeline)
    try:
        jobs.submit("lecture", "unused", "Lecture", visual=False)
        assert started.wait(2)
        job = jobs.submit("lecture", "unused", "Lecture", audio=False, visual=True)
        assert job["visual"]
        assert job_store.load()[0]["visual"]
        release.set()
        assert jobs.shutdown(timeout=5)
        assert calls == [{"audio": True, "visual": False}, {"audio": False, "visual": True}]
        assert job_store.load() == []
    finally:
        release.set()
        jobs.shutdown(timeout=5)
