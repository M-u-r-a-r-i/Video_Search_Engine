"""
api.py
The VideoRAG web server: a small JSON API plus the static website.

    GET    /                          the website
    GET    /api/videos                library (indexed + processing + failed)
    POST   /api/videos?filename=...   upload a video (raw request body)
    GET    /api/videos/{id}           one video and its processing status
    GET    /api/videos/{id}/file      the video itself (supports seeking)
    GET    /api/videos/{id}/search?q= search what is said (and shown) in the video
    POST   /api/videos/{id}/visual    add visual search to an indexed video
    GET    /api/videos/{id}/frames/{n}.jpg   key-frame thumbnail
    DELETE /api/videos/{id}           remove a video and its index
"""

import asyncio
from contextlib import asynccontextmanager

import hashlib
import mimetypes
import os
import re
import shutil
import threading
from pathlib import Path
import uuid

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from videorag.search import store
from videorag.storage import repository
from videorag.services.jobs import JobManager
from videorag.config import FRAMES_DIR, WEB_DIR, VIDEO_DIR

ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
VIDEO_ID = re.compile(r"^[0-9a-f]{16}$")


def _check_id(video_id: str) -> None:
    if not VIDEO_ID.match(video_id):
        raise HTTPException(404, "Video not found")


def create_app(jobs: JobManager | None = None) -> FastAPI:
    mutations = threading.RLock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = jobs if jobs is not None else JobManager()
        app.state.jobs = manager
        manager.start()
        try:
            yield
        finally:
            # Drain accepted work without blocking the event loop during shutdown.
            await asyncio.to_thread(manager.shutdown)

    app = FastAPI(title="VideoRAG", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)

    def _status(video_id: str) -> dict | None:
        """Merge what the index knows with what the job queue knows."""
        video = store.get_video(video_id)
        job = app.state.jobs.get(video_id)
        if video:
            status = {
                "id": video_id, "name": video["name"], "duration": video["duration"],
                "status": "ready", "has_speech": video["chunks"] > 0,
                "indexed_at": video["indexed_at"], "visual": "on" if video["visual"] else "off",
            }
            # A job may still be adding visual search to this (already searchable) video.
            if job and job.get("visual") and not video["visual"]:
                if job["status"] in ("queued", "processing"):
                    status.update(visual="processing", visual_stage=job["stage"],
                                  visual_progress=job["progress"])
                elif job["status"] == "error":
                    status.update(visual="error", visual_error=job["error"])
            return status
        if job:
            return {
                "id": video_id, "name": job["name"], "status": job["status"],
                "stage": job["stage"], "progress": job["progress"], "error": job["error"],
                "submitted_at": job["submitted_at"],
            }
        return None

    # ------------------------------------------------------------------ library
    @app.get("/api/videos")
    def list_videos() -> list[dict]:
        ready = [status for v in store.list_videos() if (status := _status(v["id"]))]
        ready_ids = {v["id"] for v in ready}
        pending = [status for j in app.state.jobs.active()
                   if j["video_id"] not in ready_ids
                   and (status := _status(j["video_id"]))
                   and status["status"] != "ready"]
        pending.sort(key=lambda v: v["submitted_at"], reverse=True)
        return pending + ready

    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str) -> dict:
        _check_id(video_id)
        status = _status(video_id)
        if status is None:
            raise HTTPException(404, "Video not found")
        return status

    @app.post("/api/videos", status_code=201)
    async def upload(request: Request, filename: str = Query(..., min_length=1),
                     visual: bool = Query(False, description="also index what is shown (slower)")) -> dict:
        """Upload a video as the raw request body; processing starts automatically.

        The file is named by its content hash, so uploading the same lecture
        again (even renamed) reuses the existing index instantly. ``visual``
        opts in to on-screen text and picture search for this lecture.
        """
        name = os.path.basename(filename)
        ext = os.path.splitext(name)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type '{ext or name}'. "
                                     f"Use one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

        os.makedirs(VIDEO_DIR, exist_ok=True)
        tmp_path = os.path.join(VIDEO_DIR, f".upload-{uuid.uuid4().hex}{ext}")
        digest = hashlib.md5()
        size = 0
        try:
            with open(tmp_path, "wb") as f:
                async for chunk in request.stream():
                    digest.update(chunk)
                    f.write(chunk)
                    size += len(chunk)
        except BaseException:
            _remove(tmp_path)
            raise
        if size == 0:
            _remove(tmp_path)
            raise HTTPException(400, "The uploaded file is empty.")

        video_id = digest.hexdigest()[:16]
        return await asyncio.to_thread(_accept_upload, video_id, tmp_path, ext, name, visual)

    def _accept_upload(video_id: str, tmp_path: str, ext: str, name: str, visual: bool) -> dict:
        # Serialize finalization against uploads, visual requests, and deletion.
        # The body has already streamed to disk; no lock spans network awaits.
        try:
            with mutations:
                video = store.get_video(video_id)
                job = app.state.jobs.get(video_id)
                known = video or job
                path = known["path"] if known else None
                if not path or not os.path.isfile(path):
                    # Reuse a finalized upload left by an interrupted request, even
                    # when its extension differs from this request's filename.
                    copies = _uploaded_copies(video_id)
                    path = str(copies[0]) if copies else os.path.join(VIDEO_DIR, video_id + ext)
                    if not os.path.isfile(path):
                        os.replace(tmp_path, path)
                    if video:
                        repository.update_video_path(video_id, path)
                if not video:
                    app.state.jobs.submit(video_id, path, name, visual=visual)
                elif visual and not store.has_visual(video_id):
                    app.state.jobs.submit(video_id, path, video["name"], audio=False, visual=True)
                return _status(video_id)
        finally:
            _remove(tmp_path)

    @app.post("/api/videos/{video_id}/visual", status_code=202)
    def enable_visual(video_id: str) -> dict:
        """Add visual search to a lecture that was processed without it."""
        _check_id(video_id)
        with mutations:
            video = store.get_video(video_id)
            if video is None:
                raise HTTPException(409, "This video is not ready yet.")
            if not os.path.exists(video["path"]):
                raise HTTPException(404, "Video file not found")
            if not video["visual"]:
                app.state.jobs.submit(video_id, video["path"], video["name"], audio=False, visual=True)
            return _status(video_id)

    @app.get("/api/videos/{video_id}/frames/{frame}.jpg")
    def frame_image(video_id: str, frame: int) -> FileResponse:
        _check_id(video_id)
        path = os.path.join(FRAMES_DIR, video_id, f"{frame:05d}.jpg")
        if frame < 0 or not os.path.exists(path):
            raise HTTPException(404, "Frame not found")
        return FileResponse(path, media_type="image/jpeg")

    @app.delete("/api/videos/{video_id}", status_code=204)
    def delete(video_id: str) -> None:
        _check_id(video_id)
        with mutations:
            job = app.state.jobs.get(video_id)
            if job and job["status"] in ("queued", "processing"):
                raise HTTPException(409, "This video is still being processed.")
            video = store.get_video(video_id)
            if video is None and job is None:
                raise HTTPException(404, "Video not found")
            path = video["path"] if video else job["path"]
            store.delete_video(video_id)
            app.state.jobs.forget(video_id)
            _remove(path)
            for copy in _uploaded_copies(video_id):
                _remove(str(copy))
            shutil.rmtree(os.path.join(FRAMES_DIR, video_id), ignore_errors=True)

    # ------------------------------------------------------------------ playback
    @app.get("/api/videos/{video_id}/file")
    def video_file(video_id: str) -> FileResponse:
        _check_id(video_id)
        video = store.get_video(video_id)
        job = app.state.jobs.get(video_id)
        path = video["path"] if video else (job["path"] if job else None)
        if not path or not os.path.exists(path):
            raise HTTPException(404, "Video file not found")
        media_type = mimetypes.guess_type(path)[0] or "video/mp4"
        return FileResponse(path, media_type=media_type)   # handles Range requests (seeking)

    # ------------------------------------------------------------------ search
    @app.get("/api/videos/{video_id}/search")
    def search(video_id: str, q: str = Query(..., min_length=1, max_length=500),
               k: int = Query(5, ge=1, le=20)) -> dict:
        _check_id(video_id)
        if not store.is_indexed(video_id):
            raise HTTPException(409, "This video is not ready to search yet.")
        visual_on = store.has_visual(video_id)
        return {"query": q, "topic": store.is_topic_query(q),
                "results": store.search(video_id, q, top_k=k),
                "visual_enabled": visual_on,
                "visual": store.search_visual(video_id, q, top_k=4) if visual_on else []}

    # ------------------------------------------------------------------ website
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(os.path.join(WEB_DIR, "index.html"))

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _uploaded_copies(video_id: str) -> list[Path]:
    """Only app-owned media files for a validated content ID, never staging files."""
    return sorted(path for path in Path(VIDEO_DIR).glob(video_id + ".*")
                  if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS)
