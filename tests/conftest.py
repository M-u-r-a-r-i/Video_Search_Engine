"""Shared isolated storage and application fixtures."""

import pytest
from fastapi.testclient import TestClient
from videorag import config
from videorag.api import application as api
from videorag.search import store
from videorag.storage import repository
from videorag.services.jobs import JobManager
from tests.helpers import _fake_embed, _fake_rerank
from tests.api_helpers import fake_pipeline, fake_clip_text, PIPELINE_CALLS


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setattr(store, "_embed", _fake_embed)
    monkeypatch.setattr(store, "_rerank", _fake_rerank)
    repository.clear_caches()
    yield
    repository.clear_caches()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "VIDEO_DIR", str(tmp_path / "videos"))
    monkeypatch.setattr(api, "FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr(store, "_clip_text", fake_clip_text)
    PIPELINE_CALLS.clear()
    jobs = JobManager(pipeline=fake_pipeline)
    with TestClient(api.create_app(jobs)) as c:
        c.jobs = jobs
        yield c
