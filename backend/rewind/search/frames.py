"""Find the moments whose frames best match a question."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import psycopg


@dataclass(frozen=True)
class Hit:
    video_id: int
    camera: str
    video_path: str
    started_at: datetime | None
    t: float
    thumb_path: str
    # Cosine similarity. Only useful for ranking: it is not a probability.
    score: float

    @property
    def clock_time(self) -> datetime | None:
        return self.started_at + timedelta(seconds=self.t) if self.started_at else None


def search(
    conn: psycopg.Connection,
    vector: np.ndarray,
    model: str,
    *,
    k: int,
    gap_s: float,
    video_id: int | None = None,
) -> list[Hit]:
    """The k best separate moments for a question."""
    limit = 200
    while True:
        hits = ranked_frames(conn, vector, model, limit, video_id)
        moments = best_moments(hits, k, gap_s)
        if len(moments) == k or len(hits) < limit:
            return moments
        # One long scene filled the list before k separate moments were found. Look deeper.
        limit *= 4


def ranked_frames(
    conn: psycopg.Connection,
    vector: np.ndarray,
    model: str,
    limit: int,
    video_id: int | None = None,
) -> list[Hit]:
    """The closest frames, best first, with neighbours left in."""
    # <=> is pgvector's cosine distance, which is 1 - cosine similarity.
    sql = """
        SELECT v.id, c.name, v.path, v.started_at, f.t_start, f.thumb_path,
               1 - (f.embedding <=> %(vector)s) AS score
        FROM frames f
        JOIN videos v ON v.id = f.video_id
        JOIN cameras c ON c.id = v.camera_id
        WHERE f.model = %(model)s
          AND (%(video_id)s::bigint IS NULL OR f.video_id = %(video_id)s)
        ORDER BY f.embedding <=> %(vector)s, f.id
        LIMIT %(limit)s
    """
    params = {"vector": vector, "model": model, "video_id": video_id, "limit": limit}
    return [Hit(*row) for row in conn.execute(sql, params)]


def best_moments(hits: Iterable[Hit], k: int, gap_s: float) -> list[Hit]:
    """The top k hits, dropping any within gap_s of a better one in the same video.

    Neighbouring frames look alike, so without this one scene can fill every place. Each hit is
    compared with the kept peaks only. Chaining neighbour to neighbour instead would let one
    moment grow until it covered the whole video.
    """
    kept: list[Hit] = []
    if k <= 0:
        return kept
    for hit in hits:
        if all(hit.video_id != p.video_id or abs(hit.t - p.t) >= gap_s for p in kept):
            kept.append(hit)
            if len(kept) == k:
                break
    return kept
