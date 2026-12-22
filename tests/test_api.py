from pathlib import Path

import pytest
import videorag.api.application as api
import videorag.search.store as store
from tests.api_helpers import CAT_FRAME, PIPELINE_CALLS


def upload(client, content=b"VIDEO-BYTES-1", filename="Lecture 1.mp4", visual=False):
    params = {"filename": filename}
    if visual:
        params["visual"] = "true"
    return client.post("/api/videos", params=params, content=content)


def test_website_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "VideoRAG" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_upload_processes_in_background_then_searches(client):
    r = upload(client)
    assert r.status_code == 201
    vid = r.json()["id"]
    assert r.json()["status"] in ("queued", "processing", "ready")

    assert client.jobs.wait_idle()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready" and v["has_speech"] and v["name"] == "Lecture 1.mp4"

    res = client.get(f"/api/videos/{vid}/search", params={"q": "what controls the learning rate step size"}).json()
    assert res["topic"] is False
    assert res["results"][0]["sentence"] == "The learning rate controls the step size."


def test_same_video_uploaded_again_is_instant_and_not_duplicated(client):
    vid = upload(client, filename="a.mp4").json()["id"]
    client.jobs.wait_idle()
    again = upload(client, filename="renamed copy.mp4")
    assert again.json()["id"] == vid and again.json()["status"] == "ready"
    assert len(client.get("/api/videos").json()) == 1


def test_duplicate_extensions_share_file_and_delete_cleans_legacy_copies(client):
    vid = upload(client, filename="a.mp4").json()["id"]
    assert client.jobs.wait_idle()
    assert upload(client, filename="a.mkv").json()["id"] == vid
    assert len(list(Path(api.VIDEO_DIR).iterdir())) == 1
    # Earlier versions could leave this extra app-owned file behind.
    Path(api.VIDEO_DIR, vid + ".mkv").write_bytes(b"old duplicate")
    assert client.delete(f"/api/videos/{vid}").status_code == 204
    assert list(Path(api.VIDEO_DIR).iterdir()) == []


def test_concurrent_duplicate_extensions_share_one_file(client):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda name: upload(client, filename=name), ["a.mp4", "a.mkv"]))
    assert all(result.status_code == 201 for result in results)
    assert len({result.json()["id"] for result in results}) == 1
    assert client.jobs.wait_idle()
    assert len(list(Path(api.VIDEO_DIR).iterdir())) == 1
    assert len(PIPELINE_CALLS) == 1


def test_reupload_restores_missing_playback_without_reindexing(client):
    vid = upload(client).json()["id"]
    assert client.jobs.wait_idle()
    Path(store.get_video(vid)["path"]).unlink()
    assert upload(client, filename="restored.mkv").status_code == 201
    assert client.get(f"/api/videos/{vid}/file").content == b"VIDEO-BYTES-1"
    assert len(PIPELINE_CALLS) == 1


def test_different_videos_with_same_name_do_not_collide(client):
    a = upload(client, b"AAA", "lecture.mp4").json()["id"]
    b = upload(client, b"BBB", "lecture.mp4").json()["id"]
    client.jobs.wait_idle()
    assert a != b
    assert {v["id"] for v in client.get("/api/videos").json()} == {a, b}


def test_processing_errors_are_reported_to_the_user(client):
    vid = upload(client, b"CORRUPT...", "broken-file.mp4").json()["id"]
    client.jobs.wait_idle()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "error" and "could not be read" in v["error"]

    vid2 = upload(client, b"CRASH...", "broken.mp4").json()["id"]
    client.jobs.wait_idle()
    assert "Something went wrong" in client.get(f"/api/videos/{vid2}").json()["error"]


def test_video_without_speech_is_ready_but_flagged(client):
    vid = upload(client, b"SILENT...", "music.mp4").json()["id"]
    client.jobs.wait_idle()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready" and v["has_speech"] is False


def test_rejects_bad_uploads(client):
    assert upload(client, b"x", "notes.pdf").status_code == 400
    assert upload(client, b"", "empty.mp4").status_code == 400


def test_video_file_supports_seeking(client):
    vid = upload(client, b"0123456789" * 100).json()["id"]
    client.jobs.wait_idle()
    r = client.get(f"/api/videos/{vid}/file", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == b"0123456789"


def test_search_before_ready_and_unknown_ids(client):
    assert client.get("/api/videos/0123456789abcdef").status_code == 404
    assert client.get("/api/videos/../../etc/passwd").status_code == 404
    assert client.get("/api/videos/0123456789abcdef/search", params={"q": "x"}).status_code == 409


def test_delete_removes_video_and_index(client):
    vid = upload(client).json()["id"]
    client.jobs.wait_idle()
    assert client.delete(f"/api/videos/{vid}").status_code == 204
    assert client.get(f"/api/videos/{vid}").status_code == 404
    assert client.get("/api/videos").json() == []
    assert not list(Path(api.VIDEO_DIR).glob("*.mp4"))


# ---------------------------------------------------------------- visual search (opt-in)
def test_visual_is_off_by_default(client):
    vid = upload(client).json()["id"]
    client.jobs.wait_idle()
    assert client.get(f"/api/videos/{vid}").json()["visual"] == "off"
    res = client.get(f"/api/videos/{vid}/search", params={"q": "gradient descent"}).json()
    assert res["visual_enabled"] is False and res["visual"] == []
    assert PIPELINE_CALLS == [{"video_id": vid, "audio": True, "visual": False}]


def test_upload_with_visual_finds_slide_text_and_pictures(client):
    vid = upload(client, visual=True).json()["id"]
    client.jobs.wait_idle()
    assert client.get(f"/api/videos/{vid}").json()["visual"] == "on"

    res = client.get(f"/api/videos/{vid}/search", params={"q": "gradient descent"}).json()
    assert res["visual_enabled"] is True
    slide = res["visual"][0]
    assert slide["source"] == "text" and slide["frame"] == 1 and "Gradient Descent" in slide["text"]
    assert slide["jump_time"] == pytest.approx(20.0 - store.FRAME_LEAD_IN)

    res = client.get(f"/api/videos/{vid}/search", params={"q": "a photo of a cat"}).json()
    pics = [r for r in res["visual"] if r["source"] == "image"]
    assert pics and pics[0]["frame"] == CAT_FRAME


def test_unrelated_query_shows_nothing_on_screen(client):
    vid = upload(client, visual=True).json()["id"]
    client.jobs.wait_idle()
    res = client.get(f"/api/videos/{vid}/search", params={"q": "zebra xylophone"}).json()
    assert res["visual"] == []


def test_enable_visual_later_without_retranscribing(client):
    vid = upload(client).json()["id"]
    client.jobs.wait_idle()
    r = client.post(f"/api/videos/{vid}/visual")
    assert r.status_code == 202 and r.json()["visual"] in ("processing", "on")
    client.jobs.wait_idle()
    assert client.get(f"/api/videos/{vid}").json()["visual"] == "on"
    assert PIPELINE_CALLS[-1] == {"video_id": vid, "audio": False, "visual": True}


def test_visual_failure_keeps_speech_search_working(client):
    vid = upload(client, b"VISFAIL...", "lecture.mp4", visual=True).json()["id"]
    client.jobs.wait_idle()
    v = client.get(f"/api/videos/{vid}").json()
    assert v["status"] == "ready" and v["visual"] == "error" and "frames" in v["visual_error"]
    assert client.get(f"/api/videos/{vid}/search", params={"q": "learning rate"}).json()["results"]


def test_frame_thumbnails_and_cleanup(client):
    vid = upload(client, visual=True).json()["id"]
    client.jobs.wait_idle()
    assert client.get(f"/api/videos/{vid}/frames/1.jpg").status_code == 200
    assert client.get(f"/api/videos/{vid}/frames/99.jpg").status_code == 404
    client.delete(f"/api/videos/{vid}")
    assert not Path(api.FRAMES_DIR, vid).exists()
    assert not store.has_visual(vid)
