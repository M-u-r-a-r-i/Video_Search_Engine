import json

import pytest

from benchmarks import run_benchmark as benchmark


def test_missing_transcript_anchor_still_scores_visual_match(tmp_path, monkeypatch, capsys):
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps({"queries": [
        {"q": "term", "answer": "missing phrase", "screen": [[10, 20]]},
        {"q": "another term", "answer": "another missing phrase"},
    ]}))
    monkeypatch.setattr(benchmark, "_index", lambda *args: "lecture")
    monkeypatch.setattr(benchmark, "transcript", lambda *args: [])
    monkeypatch.setattr(benchmark.store, "search", lambda *args, **kwargs: [])
    monkeypatch.setattr(benchmark.store, "search_visual", lambda *args, **kwargs: [
        {"jump_time": 15, "source": "text", "strong": True}])
    benchmark.main("unused", str(queries), True)
    output = capsys.readouterr().out
    assert "speech + visuals 1/1" in output
    assert "missing transcript anchors 2" in output
    assert "on the second 0/0" in output


def test_empty_benchmark_is_rejected_before_indexing(tmp_path, monkeypatch):
    queries = tmp_path / "queries.json"
    queries.write_text('{"queries": []}')
    monkeypatch.setattr(benchmark, "_index", lambda *args: pytest.fail("must not index"))
    with pytest.raises(ValueError, match="at least one query"):
        benchmark.main("unused", str(queries), False)


def test_picture_only_benchmark_without_visuals_does_not_divide_by_zero(tmp_path, monkeypatch, capsys):
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps({"queries": [{"q": "cat", "kind": "picture", "answer": None}]}))
    monkeypatch.setattr(benchmark, "_index", lambda *args: "lecture")
    monkeypatch.setattr(benchmark, "transcript", lambda *args: [])
    benchmark.main("unused", str(queries), False)
    assert "No applicable queries" in capsys.readouterr().out
