import pytest

import videorag.search.store as store
from videorag.search.store import build_chunks, fts_query, group_sections, is_topic_query, rrf_fuse

from tests.helpers import LECTURE, _sentences


# ---------------------------------------------------------------- chunking
def test_chunks_never_cut_sentences_and_overlap_by_one():
    chunks = build_chunks(LECTURE, target=12, max_seconds=20)
    assert chunks[0]["first_sent"] == 0
    assert chunks[-1]["last_sent"] == len(LECTURE) - 1
    for a, b in zip(chunks, chunks[1:]):
        assert b["first_sent"] == a["last_sent"]          # one shared sentence
    for c in chunks:
        assert c["end"] - c["start"] <= 20
        assert c["start"] == LECTURE[c["first_sent"]]["start"]


def test_single_long_sentence_still_progresses():
    sents = [{"start": 0, "end": 40, "text": "a"}, {"start": 40, "end": 80, "text": "b"}]
    chunks = build_chunks(sents, target=20, max_seconds=30)
    assert [(c["first_sent"], c["last_sent"]) for c in chunks] == [(0, 0), (1, 1)]


def test_build_chunks_empty():
    assert build_chunks([]) == []


# ---------------------------------------------------------------- helpers
def test_fts_query_is_safe_against_fts_syntax():
    assert fts_query('what is "AND" OR (x)*?') == '"what" OR "is" OR "and" OR "or" OR "x"'
    assert fts_query("???") == ""


def test_rrf_rewards_agreement():
    assert rrf_fuse([1, 2, 3], [3, 1, 4])[0] == 1
    assert set(rrf_fuse([1], [2])) == {1, 2}


# ---------------------------------------------------------------- library
def test_index_and_search_pinpoints_the_sentence():
    n = store.index_video("v1", "lec.mp4", "/x/lec.mp4", 60.0, LECTURE)
    assert n > 0 and store.is_indexed("v1")

    results = store.search("v1", "what controls the learning rate step size")
    top = results[0]
    assert top["sentence"] == "The learning rate controls the step size."
    assert top["jump_time"] == pytest.approx(LECTURE[5]["start"] - store.LEAD_IN_SECONDS)
    assert top["start"] <= LECTURE[5]["start"] <= top["end"]


def test_results_are_sorted_and_deduplicated():
    store.index_video("v1", "lec.mp4", "/x", 60.0, LECTURE)
    results = store.search("v1", "how does gradient descent work", top_k=5)  # a question: no topic boost
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    jumps = [r["jump_time"] for r in results]
    assert all(abs(a - b) >= store.DEDUPE_SECONDS for i, a in enumerate(jumps) for b in jumps[i + 1:])


def test_exact_keyword_is_found():
    store.index_video("v1", "lec.mp4", "/x", 60.0, LECTURE)
    assert "Dijkstra" in store.search("v1", "dijkstra")[0]["sentence"]


def test_unrelated_query_returns_nothing():
    store.index_video("v1", "lec.mp4", "/x", 60.0, LECTURE)
    store.MIN_SCORE, old = 0.0, store.MIN_SCORE   # fake reranker scores -1 for no overlap
    try:
        assert store.search("v1", "zebra xylophone") == []
    finally:
        store.MIN_SCORE = old


def test_no_speech_video_is_recorded_so_it_is_not_reprocessed():
    assert store.index_video("silent", "s.mp4", "/x", 30.0, []) == 0
    assert store.is_indexed("silent")
    assert store.get_video("silent")["chunks"] == 0
    assert store.search("silent", "anything") == []


def test_reindex_replaces_instead_of_duplicating():
    store.index_video("v1", "lec.mp4", "/x", 60.0, LECTURE)
    first = store.get_video("v1")["chunks"]
    store.index_video("v1", "lec.mp4", "/x", 60.0, LECTURE)
    assert store.get_video("v1")["chunks"] == first


def test_failed_index_leaves_no_partial_video():
    bad = LECTURE[:3] + [{"start": 99, "end": 100, "text": None}]  # violates NOT NULL
    with pytest.raises(Exception):
        store.index_video("v2", "bad.mp4", "/x", 60.0, bad)
    assert not store.is_indexed("v2")


def test_search_is_scoped_to_one_video():
    store.index_video("v1", "a.mp4", "/x", 60.0, LECTURE)
    store.index_video("v2", "b.mp4", "/x", 10.0, _sentences(["Photosynthesis happens in leaves."]))
    assert all("Photosynthesis" not in r["text"] for r in store.search("v1", "photosynthesis leaves"))


# ---------------------------------------------------------------- topics vs mentions
@pytest.mark.parametrize("query, topic", [
    ("brown sugar", True),
    ("gradient descent", True),
    ("explain the fourier transform in detail", True),
    ("who invented sugar cubes", False),
    ("why do cookies get chewy", False),
    ("brown sugar?", False),
    ("difference between light and dark molasses", False),
])
def test_is_topic_query(query, topic):
    assert is_topic_query(query) is topic


def test_group_sections_bridges_one_missing_passage():
    ch = lambda i: {"id": i, "first_sent": i, "last_sent": i + 1}  # noqa: E731
    groups = group_sections([ch(5), ch(1), ch(2), ch(4), ch(9)])
    assert [[c["id"] for c in g] for g in groups] == [[1, 2, 4, 5], [9]]


TOPIC_LECTURE = _sentences(
    ["Welcome back everyone.", "Last week we covered cell structure.",
     "Plants also contain chloroplasts, which matter for photosynthesis later."]       # passing mention
    + [f"Filler about the syllabus and grading, part {chr(65 + i)}." for i in range(8)]
    + ["Today the main topic is photosynthesis."]                                    # section starts here
    + [f"Photosynthesis step {i} turns light energy into chemical energy." for i in range(10)]
    + ["That wraps up the topic.", "See you next week."]
)


def test_topic_search_lands_on_start_of_explanation(monkeypatch):
    monkeypatch.setattr(store, "TOPIC_START_MARGIN", 1.0)  # fake scores are coarse
    store.index_video("bio", "bio.mp4", "/x", 200.0, TOPIC_LECTURE)
    results = store.search("bio", "photosynthesis")

    first = results[0]
    assert first["kind"] == "explained"
    assert first["sentence"] == "Today the main topic is photosynthesis."
    assert first["end"] - first["start"] >= store.EXPLAINED_MIN_SECONDS

    mention = [r for r in results if r["kind"] == "mention"]
    assert mention and "chloroplasts" in mention[0]["sentence"]


def test_question_lands_on_answer_sentence_not_section_start():
    store.index_video("bio", "bio.mp4", "/x", 200.0, TOPIC_LECTURE)
    top = store.search("bio", "which photosynthesis step 7")[0]
    assert top["sentence"].startswith("Photosynthesis step 7")
