"""SQLite schema and transaction ownership."""

import os
import sqlite3
from contextlib import contextmanager

from videorag import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS processing_jobs (
    video_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS videos (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    path       TEXT NOT NULL,
    duration   REAL NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sentences (
    video_id TEXT    NOT NULL,
    idx      INTEGER NOT NULL,
    start    REAL    NOT NULL,
    end      REAL    NOT NULL,
    text     TEXT    NOT NULL,
    PRIMARY KEY (video_id, idx)
);
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY,
    video_id   TEXT    NOT NULL,
    first_sent INTEGER NOT NULL,
    last_sent  INTEGER NOT NULL,
    start      REAL    NOT NULL,
    end        REAL    NOT NULL,
    text       TEXT    NOT NULL,
    embedding  BLOB    NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_video ON chunks(video_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, video_id UNINDEXED);

-- Optional visual index (only for videos where the user enabled it).
CREATE TABLE IF NOT EXISTS visual_index (
    video_id   TEXT PRIMARY KEY,
    frames     INTEGER NOT NULL,
    indexed_at REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    id             INTEGER PRIMARY KEY,
    video_id       TEXT    NOT NULL,
    idx            INTEGER NOT NULL,
    start          REAL    NOT NULL,
    end            REAL    NOT NULL,
    text           TEXT    NOT NULL,
    text_embedding BLOB,
    clip_embedding BLOB    NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_video ON frames(video_id);
CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(text, video_id UNINDEXED);
"""


@contextmanager
def connect():
    """Yield a connection inside one transaction, then close it.

    A fresh connection per call avoids sharing connections across request threads.
    The transaction commits on success and rolls back on any exception.
    """
    os.makedirs(os.path.dirname(os.path.abspath(config.DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        with conn:
            yield conn
    finally:
        conn.close()

