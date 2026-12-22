"""Index preparation and hybrid retrieval, independent of SQL persistence."""

import re
import numpy as np

from videorag.storage import repository
from videorag.storage.database import connect as _connect
from videorag.storage.repository import is_indexed, get_video, list_videos, delete_video, has_visual
from videorag.search.models import _embed, _rerank
from videorag.search.settings import (
    CHUNK_TARGET_SECONDS,
    CHUNK_MAX_SECONDS,
    CANDIDATES,
    RRF_K,
    STRONG_SCORE,
    MIN_SCORE,
    LEAD_IN_SECONDS,
    DEDUPE_SECONDS,
    RELEVANT_SCORE,
    EXPAND_ROUNDS,
    SECTION_BONUS,
    TOPIC_MAX_WORDS,
    TOPIC_START_MARGIN,
    EXPLAINED_MIN_SECONDS,
    VISUAL_CANDIDATES,
    CLIP_MIN_SIMILARITY,
    CLIP_MIN_Z,
    CLIP_STRONG_Z,
    FRAME_LEAD_IN,
)

def index_video(video_id: str, name: str, path: str, duration: float, sentences: list[dict]) -> int:
    """Prepare passage embeddings, then persist the complete index atomically."""
    chunks = build_chunks(sentences)
    embeddings = _embed([c["text"] for c in chunks]) if chunks else None
    return repository.index_video(video_id, name, path, duration, sentences, chunks, embeddings)


def index_frames(video_id: str, frames: list[dict]) -> int:
    """Prepare OCR embeddings before opening a write transaction."""
    texts = [f["text"] for f in frames]
    with_text = [i for i, text in enumerate(texts) if text]
    vectors = dict(zip(with_text, _embed([texts[i] for i in with_text]))) if with_text else {}
    return repository.index_frames(video_id, frames, vectors)


def build_chunks(
    sentences: list[dict],
    target: float = CHUNK_TARGET_SECONDS,
    max_seconds: float = CHUNK_MAX_SECONDS,
) -> list[dict]:
    """Group sentences into overlapping chunks that never cut a sentence.

    Each chunk grows sentence by sentence until it covers *target* seconds
    (without exceeding *max_seconds*); consecutive chunks share one sentence
    so an idea spanning a boundary is still found.

    Returns:
        ``[{first_sent, last_sent, start, end, text}]`` (sentence indices
        are inclusive positions in *sentences*).
    """
    chunks: list[dict] = []
    n = len(sentences)
    i = 0
    while i < n:
        j = i
        while (j + 1 < n
               and sentences[j]["end"] - sentences[i]["start"] < target
               and sentences[j + 1]["end"] - sentences[i]["start"] <= max_seconds):
            j += 1
        chunks.append({
            "first_sent": i,
            "last_sent": j,
            "start": sentences[i]["start"],
            "end": sentences[j]["end"],
            "text": " ".join(s["text"] for s in sentences[i:j + 1]),
        })
        if j + 1 >= n:
            break
        i = j if j > i else j + 1   # overlap by one sentence
    return chunks


def fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 query: any word may match (OR)."""
    words = re.findall(r"\w+", query.lower())
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def rrf_fuse(*rankings: list[int], k: int = RRF_K) -> list[int]:
    """Reciprocal-rank fusion of several ranked id lists (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _keyword_candidates(conn, video_id: str, query: str, limit: int) -> list[int]:
    q = fts_query(query)
    if not q:
        return []
    return repository.keyword_ids(conn, video_id, q, limit)


def _meaning_candidates(conn, video_id: str, query: str, limit: int) -> list[int]:
    ids, mat = repository.video_embeddings(conn, video_id)
    if len(ids) == 0:
        return []
    sims = mat @ _embed([query])[0]
    top = np.argsort(-sims)[:limit]
    return [int(ids[i]) for i in top]


_QUESTION_WORDS = {
    "what", "why", "how", "when", "who", "whom", "whose", "where", "which",
    "is", "are", "was", "were", "do", "does", "did", "can", "could",
    "should", "would", "will",
}

_TOPIC_PREFIXES = ("explain", "define", "describe", "overview of", "introduction to",
                   "intro to", "about")


def is_topic_query(query: str) -> bool:
    """True for "show me where X is covered" searches, False for specific questions.

    Topic searches ("brown sugar", "explain gradient descent") should land where
    the lecturer *starts* explaining the topic; questions ("who invented sugar
    cubes?") should land on the sentence that answers them.
    """
    q = query.lower().strip()
    if q.startswith(_TOPIC_PREFIXES):
        return True
    words = re.findall(r"[a-z0-9']+", q)
    if not words or "?" in q or words[0] in _QUESTION_WORDS:
        return False
    return len(words) <= TOPIC_MAX_WORDS


def group_sections(chunks: list[dict], max_gap: int = 1) -> list[list[dict]]:
    """Group relevant chunks into sections of consecutive passages (by time).

    Chunk ids are consecutive within a video. Up to *max_gap* unlisted chunks
    may sit between two members of a section: lecturers often spend a passage
    on a detail without naming the topic ("it only works in early spring"),
    and that should not split the explanation in two.
    """
    sections: list[list[dict]] = []
    for c in sorted(chunks, key=lambda c: c["id"]):
        if sections and c["id"] - sections[-1][-1]["id"] <= 1 + max_gap:
            sections[-1].append(c)
        else:
            sections.append([c])
    return sections


def _score_chunks(conn, video_id: str, query: str) -> dict[int, dict]:
    """Retrieve candidate chunks, rerank them, and grow relevant runs outward.

    Neighbours of relevant chunks are scored too (a few rounds), so a section's
    true extent is known even if its middle or edges were not retrieved.
    """
    candidates = rrf_fuse(
        _keyword_candidates(conn, video_id, query, CANDIDATES),
        _meaning_candidates(conn, video_id, query, CANDIDATES),
    )[:CANDIDATES]
    scored: dict[int, dict] = {}
    to_score = candidates
    for _ in range(1 + EXPAND_ROUNDS):
        if not to_score:
            break
        rows = repository.chunks_by_ids(conn, video_id, to_score)
        for c, score in zip(rows, _rerank(query, [c["text"] for c in rows])):
            c["score"] = score
            scored[c["id"]] = c
        # Next round: unscored neighbours (adjacent chunk ids) of relevant chunks.
        to_score = sorted({
            n for c in rows if c["score"] >= RELEVANT_SCORE
            for n in (c["id"] - 1, c["id"] + 1) if n not in scored
        })
    return scored


def search(video_id: str, query: str, top_k: int = 5) -> list[dict]:
    """Find the moments in a video that answer *query*.

    Relevant passages that follow one another are grouped into a *section*.
    A section of several passages is where a topic is explained; a lone
    passage is a passing mention. Explanations rank above mentions for topic
    searches, and each result appears once instead of once per passage.

    Returns:
        Up to *top_k* results, best first::

            {jump_time, sentence, start, end, text, score, strong, kind}

        ``jump_time`` is where playback should start: the start of the
        explanation for topic searches, or the answering sentence for
        questions. ``start``/``end`` span the whole section, ``text`` is the
        passage around ``sentence``. ``kind`` is ``"explained"`` (a section of at
        least a minute) or ``"mention"``. ``strong`` is False for weak matches, which
        are still shown so a correct answer is never hidden by a hard cutoff.
    """
    query = query.strip()
    if not query:
        return []
    topic = is_topic_query(query)

    with _connect() as conn:
        scored = _score_chunks(conn, video_id, query)
        relevant = [c for c in scored.values() if c["score"] >= RELEVANT_SCORE]
        sections = group_sections(relevant)
        # Weakly related lone passages fill any remaining slots, so a correct
        # but low-confidence answer is still offered.
        covered = {i for sec in sections for i in range(sec[0]["id"], sec[-1]["id"] + 1)}
        sections += [[c] for c in scored.values()
                     if c["id"] not in covered and c["score"] >= MIN_SCORE]

        def explained(sec: list[dict]) -> bool:
            return sec[-1]["end"] - sec[0]["start"] >= EXPLAINED_MIN_SECONDS

        def rank(sec: list[dict]) -> float:
            best = max(c["score"] for c in sec)
            if topic and explained(sec) and best >= RELEVANT_SCORE:
                best += SECTION_BONUS * min(len(sec) - 1, 3)
            return best

        sections = sorted(sections, key=rank, reverse=True)[:top_k * 2]
        if not sections:
            return []

        # Sentences to choose the jump point from: for a topic, the opening of
        # the section; for a question, the section's single best passage.
        sents_by_sec = []
        for sec in sections:
            pool = sec[:2] if topic else [max(sec, key=lambda c: c["score"])]
            lo, hi = min(c["first_sent"] for c in pool), max(c["last_sent"] for c in pool)
            sents_by_sec.append(repository.sentences_between(conn, video_id, lo, hi))

    flat = [s for sents in sents_by_sec for s in sents]
    for s, score in zip(flat, _rerank(query, [s["text"] for s in flat])):
        s["score"] = score

    results: list[dict] = []
    for sec, sents in zip(sections, sents_by_sec):
        if not sents:
            continue
        best = max(sents, key=lambda s: s["score"])
        if topic and explained(sec):
            # Where the explanation starts: the first sentence that is itself
            # about the topic and nearly as relevant as the best one.
            floor = max(best["score"] - TOPIC_START_MARGIN, RELEVANT_SCORE)
            best = next((s for s in sents if s["score"] >= floor), best)
        jump = round(max(0.0, best["start"] - LEAD_IN_SECONDS), 2)
        if any(abs(jump - r["jump_time"]) < DEDUPE_SECONDS for r in results):
            continue  # same moment already reported by a higher-ranked section
        host = next((c for c in sec if c["first_sent"] <= best["idx"] <= c["last_sent"]), sec[0])
        top = max(c["score"] for c in sec)
        results.append({
            "jump_time": jump,
            "sentence": best["text"],
            "start": sec[0]["start"],
            "end": sec[-1]["end"],
            "text": host["text"],
            "score": round(top, 3),
            "strong": top >= STRONG_SCORE,
            "kind": "explained" if explained(sec) else "mention",
        })
        if len(results) == top_k:
            break
    return results


def _clip_text(query: str) -> np.ndarray:
    from videorag.media import visual
    return visual.embed_text(query)


def search_visual(video_id: str, query: str, top_k: int = 4) -> list[dict]:
    """Moments where the query is *shown*: on-screen text, or a matching picture.

    Returns:
        Up to *top_k* results, best first::

            {jump_time, start, end, frame, source, text, score, strong}

        ``source`` is ``"text"`` (the words appear on screen, e.g. a slide)
        or ``"image"`` (the picture matches the description). ``frame`` is
        the key-frame number, used to show a thumbnail.
    """
    query = query.strip()
    if not query:
        return []
    with _connect() as conn:
        data = repository.video_frames(conn, video_id)
        if not data["rows"]:
            return []
        q = fts_query(query)
        keyword = repository.keyword_ids(conn, video_id, q, VISUAL_CANDIDATES, frames=True)

    # On-screen text: keyword + meaning candidates, reranked like speech.
    meaning: list[int] = []
    if data["text_ids"]:
        sims = data["text"] @ _embed([query])[0]
        meaning = [data["text_ids"][i] for i in np.argsort(-sims)[:VISUAL_CANDIDATES]]
    cands = [data["by_id"][i] for i in rrf_fuse(keyword, meaning)[:VISUAL_CANDIDATES]
             if i in data["by_id"]]
    text_hits = [(f, "text", s, s >= STRONG_SCORE)
                 for f, s in zip(cands, _rerank(query, [f["text"] for f in cands]))
                 if s >= RELEVANT_SCORE]
    text_hits.sort(key=lambda h: h[2], reverse=True)

    # Pictures: CLIP similarity, kept only if the frame clearly stands out.
    image_hits = []
    if len(data["rows"]) >= 3:
        sims = data["clip"] @ _clip_text(query)
        mean, std = float(sims.mean()), float(sims.std()) or 1e-6
        for i in np.argsort(-sims)[:top_k * 3]:
            z = (float(sims[i]) - mean) / std
            if sims[i] >= CLIP_MIN_SIMILARITY and z >= CLIP_MIN_Z:
                image_hits.append((data["rows"][i], "image", z, z >= CLIP_STRONG_Z))

    # When something matches clearly, weak picture guesses are just noise.
    if any(h[3] for h in text_hits + image_hits):
        image_hits = [h for h in image_hits if h[3]]

    results: list[dict] = []
    for f, source, score, strong in text_hits + image_hits:
        jump = round(max(0.0, f["start"] - FRAME_LEAD_IN), 2)
        if any(abs(jump - r["jump_time"]) < DEDUPE_SECONDS for r in results):
            continue
        results.append({
            "jump_time": jump, "start": f["start"], "end": f["end"], "frame": f["idx"],
            "source": source, "text": f["text"], "score": round(float(score), 3),
            "strong": bool(strong),
        })
        if len(results) == top_k:
            break
    return results
