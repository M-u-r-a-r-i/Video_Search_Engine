"""Durable processing intent. Completed indexes remain the source of truth."""

import json

from videorag.storage.database import connect


def save(job: dict) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO processing_jobs (video_id, payload) VALUES (?, ?)"
            " ON CONFLICT(video_id) DO UPDATE SET payload = excluded.payload",
            (job["video_id"], json.dumps(job)),
        )


def load() -> list[dict]:
    with connect() as conn:
        jobs = [json.loads(row[0]) for row in conn.execute("SELECT payload FROM processing_jobs")]
    return sorted(jobs, key=lambda job: job["submitted_at"])


def delete(video_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM processing_jobs WHERE video_id = ?", (video_id,))
