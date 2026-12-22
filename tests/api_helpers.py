"""Fake media pipeline for API tests."""

import os
from pathlib import Path

import numpy as np
from videorag.api import application as api
from videorag.search import store
from videorag.media.tools import ProcessingError
from tests.helpers import LECTURE

def _unit(i, dim=512):
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


# Key frames of the fake lecture: two slides with text, then pictures.
FAKE_FRAMES = [
    {"start": 0.0, "end": 20.0, "text": "Welcome to Optimisation 101", "embedding": _unit(0)},
    {"start": 20.0, "end": 45.0, "text": "Gradient Descent: w = w - lr * grad", "embedding": _unit(1)},
] + [
    {"start": 45.0 + 25 * k, "end": 70.0 + 25 * k, "text": "", "embedding": _unit(2 + k)}
    for k in range(6)
]
CAT_FRAME = 7   # the last frame "shows a cat"

PIPELINE_CALLS = []


def fake_pipeline(video_id, path, name, report, audio=True, visual=False):
    """Stands in for ffmpeg + Whisper (+ OCR/CLIP): indexes canned data."""
    PIPELINE_CALLS.append({"video_id": video_id, "audio": audio, "visual": visual})
    with open(path, "rb") as f:
        content = f.read()
    if audio:
        report("Transcribing speech", 0.5)
        if content.startswith(b"NOAUDIO"):
            raise ProcessingError("This video has no audio track, so there is no speech to search.")
        if content.startswith(b"CRASH"):
            raise RuntimeError("boom")
        sentences = [] if content.startswith(b"SILENT") else LECTURE
        store.index_video(video_id, name, path, 60.0, sentences)
    if visual:
        report("Reading slides and on-screen text", 0.5)
        if content.startswith(b"VISFAIL"):
            raise ProcessingError("Could not read the video frames.")
        thumbs = os.path.join(api.FRAMES_DIR, video_id)
        os.makedirs(thumbs, exist_ok=True)
        for i in range(len(FAKE_FRAMES)):
            Path(thumbs, f"{i:05d}.jpg").write_bytes(b"fake-jpeg")
        store.index_frames(video_id, FAKE_FRAMES)


def fake_clip_text(query):
    """'cat' queries point at the cat frame; anything else matches nothing in particular."""
    if "cat" in query.lower():
        return _unit(2 + 5)
    v = np.full(512, 0.01, dtype=np.float32)
    return v / np.linalg.norm(v)


