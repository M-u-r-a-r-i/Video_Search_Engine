"""
jobs.py
Background processing: videos are transcribed and indexed one at a time on a
worker thread, while the website polls their progress.
"""

import logging
import os
import queue
import shutil
import threading
import time
from collections.abc import Callable

from videorag.media import audio as processor
from videorag.search import store
from videorag.storage import job_store
from videorag.config import FRAMES_DIR

logger = logging.getLogger(__name__)

Reporter = Callable[[str, float], None]   # (stage label, progress 0..1)


def process_video(video_id: str, path: str, name: str, report: Reporter, *,
                  audio: bool = True, visual: bool = False) -> None:
    """Pipeline for one video.

    audio:  probe → extract audio → transcribe → index speech. After this
            step the lecture is searchable, even if visuals are still running.
    visual: key frames → on-screen text (OCR) + picture embeddings (CLIP).
            Optional and opt-in, because it is slower and needs extra models.
    """
    if audio:
        try:
            info = processor.probe_video(path)
            sentences = []
            if info["has_audio"]:
                report("Extracting audio", 0.0)
                audio_path = processor.extract_audio(path, video_id)
                report("Transcribing speech", 0.0)
                sentences = processor.transcribe_audio(
                    audio_path, info["duration"],
                    on_progress=lambda p: report("Transcribing speech", p),
                )
            report("Building search index", 1.0)
            store.index_video(video_id, name, path, info["duration"], sentences)
        finally:
            processor.cleanup_audio(video_id)
    if visual:
        from videorag.media import visual as vis
        video = store.get_video(video_id)
        duration = video["duration"] if video else processor.probe_video(path)["duration"]
        thumbs = os.path.join(FRAMES_DIR, video_id)
        shutil.rmtree(thumbs, ignore_errors=True)
        try:
            frames = vis.analyse_video(path, thumbs, duration, report)
            report("Building visual index", 1.0)
            store.index_frames(video_id, frames)
        except BaseException:
            shutil.rmtree(thumbs, ignore_errors=True)
            raise


class JobManager:
    """Runs processing jobs sequentially on one daemon thread.

    Whisper is CPU/GPU heavy, so running videos one after another is faster
    overall than running them in parallel. Accepted jobs and errors are saved
    in SQLite. On startup interrupted jobs resume from their incomplete stage;
    failed jobs remain visible until retried or deleted.
    """

    def __init__(self, pipeline: Callable[..., None] = process_video):
        self._pipeline = pipeline
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False

    def _start_locked(self) -> None:
        if self._closed:
            raise RuntimeError("The processing queue is closed")
        if self._thread is None:
            self._recover_locked()
            self._thread = threading.Thread(target=self._run, name="videorag-worker", daemon=True)
            self._thread.start()

    def _recover_locked(self) -> None:
        for job in job_store.load():
            video_id = job["video_id"]
            self._jobs[video_id] = job
            if job["status"] == "error":
                continue
            job["audio"] = job["audio"] and not store.is_indexed(video_id)
            needs_visual = job["visual"] and not store.has_visual(video_id)
            job["visual"] = needs_visual
            if not job["audio"] and not needs_visual:
                job.update(status="ready", stage="Done", progress=1.0, error=None)
                job_store.delete(video_id)
            elif not os.path.isfile(job["path"]):
                job.update(status="error", error="Video file is missing. Upload it again to retry.")
                job_store.save(job)
            else:
                job.update(status="queued", stage="Resuming after restart", progress=0.0, error=None)
                job_store.save(job)
                self._queue.put(video_id)

    def start(self) -> None:
        """Start once; construction itself does not create a worker."""
        with self._lock:
            self._start_locked()

    def shutdown(self, timeout: float | None = None) -> bool:
        """Reject new work, drain accepted jobs, then join the worker.

        A timeout returns False if processing is still running; it does not
        interrupt media processing. Calling again can wait for completion.
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                if self._thread is not None:
                    self._queue.put(None)
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def submit(self, video_id: str, path: str, name: str, *,
               audio: bool = True, visual: bool = False) -> dict:
        """Queue a video unless it is already queued or processing.

        ``audio=False, visual=True`` adds visual search to an indexed video.
        """
        with self._lock:
            self._start_locked()
            job = self._jobs.get(video_id)
            if job and job["status"] in ("queued", "processing"):
                if visual and not job["visual"]:
                    upgraded = dict(job, visual=True)
                    job_store.save(upgraded)
                    job.update(upgraded)
                return dict(job)
            job = {
                "video_id": video_id, "name": name, "path": path,
                "status": "queued", "stage": "Waiting in queue", "progress": 0.0,
                "error": None, "submitted_at": time.time(),
                "audio": audio, "visual": visual,
            }
            job_store.save(job)  # Commit intent before the worker can take it.
            self._jobs[video_id] = job
            self._queue.put(video_id)
            return dict(job)

    def get(self, video_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(video_id)
            return dict(job) if job else None

    def active(self) -> list[dict]:
        """Jobs that are not finished successfully (queued, processing, failed)."""
        with self._lock:
            return [dict(j) for j in self._jobs.values() if j["status"] != "ready"]

    def forget(self, video_id: str) -> None:
        with self._lock:
            job = self._jobs.get(video_id)
            if job and job["status"] not in ("queued", "processing"):
                job_store.delete(video_id)
                del self._jobs[video_id]

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Block until every queued job has finished (used by tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------ worker
    def _update(self, video_id: str, **fields) -> None:
        with self._lock:
            self._jobs[video_id].update(fields)
            if "status" in fields:
                job_store.save(self._jobs[video_id])

    def _run(self) -> None:
        while True:
            video_id = self._queue.get()
            try:
                if video_id is None:
                    return
                job = self.get(video_id)
                self._update(video_id, status="processing", stage="Starting", progress=0.0)

                def report(stage: str, progress: float, _vid=video_id) -> None:
                    self._update(_vid, stage=stage, progress=round(progress, 3))

                self._pipeline(video_id, job["path"], job["name"], report,
                               audio=job["audio"], visual=job["visual"])
                did_visual = job["visual"]
                while True:
                    with self._lock:
                        current = self._jobs[video_id]
                        if did_visual or not current["visual"]:
                            # Atomic with submit(): an upgrade cannot slip between
                            # the final flag check and publishing completion.
                            job_store.delete(video_id)
                            current.update(status="ready", stage="Done", progress=1.0)
                            break
                    self._pipeline(video_id, job["path"], job["name"], report,
                                   audio=False, visual=True)
                    did_visual = True
            except processor.ProcessingError as exc:
                self._update(video_id, status="error", error=str(exc))
            except Exception:
                logger.exception("Processing failed for %s", video_id)
                self._update(video_id, status="error",
                             error="Something went wrong while processing this video. "
                                   "Details are in the terminal running VideoRAG.")
            finally:
                self._queue.task_done()
