"""Persist prepared indexes and expose database reads to retrieval.

This layer does not load or run ML models.
"""

import sqlite3
import threading
import time

import numpy as np

from videorag.storage.database import connect as _connect

_emb_cache = {}
_frame_cache = {}
_emb_cache_lock = threading.Lock()

def video_embeddings(conn: sqlite3.Connection, video_id: str) -> tuple[np.ndarray, np.ndarray]:
    with _emb_cache_lock:
        if video_id not in _emb_cache:
            rows = conn.execute(
                "SELECT id, embedding FROM chunks WHERE video_id = ? ORDER BY id",
                (video_id,),
            ).fetchall()
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            mat = (np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                   if rows else np.zeros((0, 0), dtype=np.float32))
            _emb_cache[video_id] = (ids, mat)
        return _emb_cache[video_id]


def is_indexed(video_id: str) -> bool:
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM videos WHERE id = ?", (video_id,)).fetchone() is not None


def get_video(video_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        if row is None:
            return None
        video = dict(row)
        video["chunks"] = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE video_id = ?", (video_id,)
        ).fetchone()[0]
        video["visual"] = conn.execute(
            "SELECT 1 FROM visual_index WHERE video_id = ?", (video_id,)
        ).fetchone() is not None
        return video


def list_videos() -> list[dict]:
    """All indexed videos, newest first, with their passage counts."""
    with _connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT v.id, v.name, v.path, v.duration, v.indexed_at,"
            "       (SELECT COUNT(*) FROM chunks c WHERE c.video_id = v.id) AS chunks,"
            "       EXISTS (SELECT 1 FROM visual_index x WHERE x.video_id = v.id) AS visual"
            " FROM videos v ORDER BY v.indexed_at DESC"
        )]


def delete_video(video_id: str) -> None:
    with _connect() as conn:
        _delete_rows(conn, video_id)
        _delete_frames(conn, video_id)
    with _emb_cache_lock:
        _emb_cache.pop(video_id, None)
        _frame_cache.pop(video_id, None)


def _delete_rows(conn: sqlite3.Connection, video_id: str) -> None:
    conn.execute("DELETE FROM chunks_fts WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM chunks WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM sentences WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))


def index_video(
    video_id: str,
    name: str,
    path: str,
    duration: float,
    sentences: list[dict],
    chunks: list[dict],
    embeddings: np.ndarray | None,
) -> int:
    """Store a transcribed video. All-or-nothing: a crash leaves no partial index.

    A video with no speech is still recorded (with zero chunks) so it is not
    re-processed on every upload.

    Returns:
        Number of chunks indexed.
    """
    with _connect() as conn:  # one transaction: all rows land, or none do
        _delete_rows(conn, video_id)
        conn.execute(
            "INSERT INTO videos (id, name, path, duration, indexed_at) VALUES (?, ?, ?, ?, ?)",
            (video_id, name, path, duration, time.time()),
        )
        conn.executemany(
            "INSERT INTO sentences (video_id, idx, start, end, text) VALUES (?, ?, ?, ?, ?)",
            [(video_id, i, s["start"], s["end"], s["text"]) for i, s in enumerate(sentences)],
        )
        for c, emb in zip(chunks, embeddings if embeddings is not None else []):
            cur = conn.execute(
                "INSERT INTO chunks (video_id, first_sent, last_sent, start, end, text, embedding)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (video_id, c["first_sent"], c["last_sent"], c["start"], c["end"],
                 c["text"], emb.tobytes()),
            )
            conn.execute(
                "INSERT INTO chunks_fts (rowid, text, video_id) VALUES (?, ?, ?)",
                (cur.lastrowid, c["text"], video_id),
            )
    with _emb_cache_lock:
        _emb_cache.pop(video_id, None)
    return len(chunks)


def _delete_frames(conn: sqlite3.Connection, video_id: str) -> None:
    conn.execute("DELETE FROM frames_fts WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM frames WHERE video_id = ?", (video_id,))
    conn.execute("DELETE FROM visual_index WHERE video_id = ?", (video_id,))


def has_visual(video_id: str) -> bool:
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM visual_index WHERE video_id = ?",
                            (video_id,)).fetchone() is not None


def index_frames(video_id: str, frames: list[dict], text_vecs: dict) -> int:
    """Store key frames ``[{start, end, text, embedding}]``. All-or-nothing.

    A frame's ``idx`` is its position, which is also its thumbnail's name.
    """
    with _connect() as conn:
        _delete_frames(conn, video_id)
        for i, f in enumerate(frames):
            tv = text_vecs.get(i)
            cur = conn.execute(
                "INSERT INTO frames (video_id, idx, start, end, text, text_embedding, clip_embedding)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (video_id, i, f["start"], f["end"], f["text"],
                 tv.tobytes() if tv is not None else None,
                 np.asarray(f["embedding"], dtype=np.float32).tobytes()),
            )
            if f["text"]:
                conn.execute("INSERT INTO frames_fts (rowid, text, video_id) VALUES (?, ?, ?)",
                             (cur.lastrowid, f["text"], video_id))
        conn.execute("INSERT INTO visual_index (video_id, frames, indexed_at) VALUES (?, ?, ?)",
                     (video_id, len(frames), time.time()))
    with _emb_cache_lock:
        _frame_cache.pop(video_id, None)
    return len(frames)


def video_frames(conn: sqlite3.Connection, video_id: str) -> dict:
    with _emb_cache_lock:
        if video_id not in _frame_cache:
            rows = [dict(r) for r in conn.execute(
                "SELECT id, idx, start, end, text, text_embedding, clip_embedding"
                " FROM frames WHERE video_id = ? ORDER BY idx", (video_id,))]
            clip = (np.vstack([np.frombuffer(r["clip_embedding"], dtype=np.float32) for r in rows])
                    if rows else np.zeros((0, 0), dtype=np.float32))
            text_rows = [r for r in rows if r["text_embedding"] is not None]
            text_mat = (np.vstack([np.frombuffer(r["text_embedding"], dtype=np.float32) for r in text_rows])
                        if text_rows else np.zeros((0, 0), dtype=np.float32))
            for r in rows:
                del r["clip_embedding"], r["text_embedding"]
            _frame_cache[video_id] = {
                "rows": rows, "by_id": {r["id"]: r for r in rows}, "clip": clip,
                "text_ids": [r["id"] for r in text_rows], "text": text_mat,
            }
        return _frame_cache[video_id]


def clear_caches() -> None:
    """Clear process-local matrices, including when switching test databases."""
    with _emb_cache_lock:
        _emb_cache.clear()
        _frame_cache.clear()


def keyword_ids(conn, video_id: str, query: str, limit: int, *, frames=False) -> list[int]:
    if not query:
        return []
    table = "frames_fts" if frames else "chunks_fts"
    return [r[0] for r in conn.execute(
        f"SELECT rowid FROM {table} WHERE {table} MATCH ? AND video_id = ?"
        f" ORDER BY bm25({table}) LIMIT ?", (query, video_id, limit))]


def chunks_by_ids(conn, video_id: str, ids: list[int]) -> list[dict]:
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    return [dict(r) for r in conn.execute(
        "SELECT id, first_sent, last_sent, start, end, text FROM chunks"
        f" WHERE video_id = ? AND id IN ({marks})", (video_id, *ids))]


def sentences_between(conn, video_id: str, lo: int, hi: int) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT idx, start, text FROM sentences WHERE video_id = ? AND idx BETWEEN ? AND ?"
        " ORDER BY idx", (video_id, lo, hi))]


def transcript(video_id: str) -> list[dict]:
    with _connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT start, end, text FROM sentences WHERE video_id = ? ORDER BY idx",
            (video_id,))]


def update_video_path(video_id: str, path: str) -> None:
    """Restore playback when a missing indexed video is uploaded again."""
    with _connect() as conn:
        conn.execute("UPDATE videos SET path = ? WHERE id = ?", (path, video_id))
