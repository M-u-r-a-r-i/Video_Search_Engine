from videorag.media import visual
from videorag.search import store
from videorag.services import jobs


def test_video_without_audio_can_be_indexed_visually(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr(jobs.processor, "probe_video", lambda path: {"duration": 60, "has_audio": False})
    monkeypatch.setattr(jobs.processor, "cleanup_audio", lambda video_id: None)

    def unexpected(*args, **kwargs):
        raise AssertionError("Audio processing should be skipped")

    monkeypatch.setattr(jobs.processor, "extract_audio", unexpected)
    calls = []
    monkeypatch.setattr(visual, "analyse_video", lambda *args: calls.append(args) or [])
    jobs.process_video("lecture", "unused", "Lecture", lambda *args: None, visual=True)
    assert store.get_video("lecture")["chunks"] == 0
    assert store.has_visual("lecture")
    assert len(calls) == 1


def test_empty_frame_extraction_cleans_temporary_directory(tmp_path, monkeypatch):
    work = tmp_path / "sampled"
    work.mkdir()
    monkeypatch.setattr(visual, "check_ffmpeg", lambda: None)
    monkeypatch.setattr(visual.tempfile, "mkdtemp", lambda **kwargs: str(work))
    monkeypatch.setattr(visual.subprocess, "run", lambda *args, **kwargs: None)
    assert visual.extract_keyframes("unused", str(tmp_path / "thumbs"), 0) == []
    assert not work.exists()
