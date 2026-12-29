"""A job queue in PostgreSQL."""

from uuid import UUID

import psycopg

LEASE_S = 60
MAX_ATTEMPTS = 3


def enqueue(conn: psycopg.Connection, video_id: int) -> None:
    """Queue a video unless it is already waiting or running. Commit together with the video row."""
    conn.execute(
        "INSERT INTO jobs (video_id) VALUES (%s)"
        " ON CONFLICT (video_id) WHERE status IN ('queued', 'running') DO NOTHING",
        (video_id,),
    )


def claim(conn: psycopg.Connection, worker: UUID) -> tuple[int, int] | None:
    """Take the oldest job that is free. Returns (job id, video id).

    SKIP LOCKED makes a second worker step past a row the first is claiming, so they never wait for
    each other or take the same job. A running job whose lease has lapsed is free again: its worker
    crashed or lost power.
    """
    with conn.transaction():
        # A job that keeps crashing its worker must not be retried for ever.
        conn.execute(
            "WITH dead AS (UPDATE jobs SET status = 'failed', error = 'The worker stopped"
            " unexpectedly each time' WHERE status = 'running' AND lease_until < now()"
            " AND attempts >= %s RETURNING video_id)"
            " UPDATE videos SET status = 'failed' WHERE id IN (SELECT video_id FROM dead)",
            (MAX_ATTEMPTS,),
        )
        return conn.execute(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, locked_by = %s,"
            " lease_until = now() + make_interval(secs => %s), progress = 0, error = NULL"
            " WHERE id = (SELECT id FROM jobs WHERE status = 'queued'"
            "   OR (status = 'running' AND lease_until < now())"
            "   ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1)"
            " RETURNING id, video_id",
            (worker, LEASE_S),
        ).fetchone()


def renew(conn: psycopg.Connection, job_id: int, worker: UUID, progress: float) -> bool:
    """Keep the claim. False means another worker has taken the job over."""
    with conn.transaction():
        return (
            conn.execute(
                "UPDATE jobs SET lease_until = now() + make_interval(secs => %s), progress = %s"
                " WHERE id = %s AND locked_by = %s AND status = 'running'",
                (LEASE_S, progress, job_id, worker),
            ).rowcount
            == 1
        )


def finish(conn: psycopg.Connection, job_id: int, worker: UUID, error: str | None = None) -> None:
    """Close the job, unless it was taken over."""
    with conn.transaction():
        conn.execute(
            "UPDATE jobs SET status = %s, error = %s, progress = CASE WHEN %s THEN 1 ELSE progress"
            " END WHERE id = %s AND locked_by = %s AND status = 'running'",
            ("failed" if error else "done", error, error is None, job_id, worker),
        )
