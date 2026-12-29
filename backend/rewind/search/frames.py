"""Find the moments whose frames best match a question."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import psycopg


@dataclass(frozen=True)
class Hit:
    video_id: int
    t: float
    t_end: float
    thumb_path: str
    # Cosine similarity with the question. Useful for ranking within one video only.
    score: float
    # How far the score is above this video's average for the same question.
    margin: float


def search(
    conn: psycopg.Connection,
    vector: np.ndarray,
    model: str,
    *,
    k: int,
    gap_s: float,
    video_id: int | None = None,
    after: float = 0,
    before: float = float("inf"),
) -> list[Hit]:
    """The k best separate moments for a question."""
    limit = 200
    while True:
        hits = ranked_frames(conn, vector, model, limit, video_id, after, before)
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
    after: float = 0,
    before: float = float("inf"),
) -> list[Hit]:
    """The closest frames, best first, with neighbours left in.

    Ranked by margin. The camera's background is in every frame, so some questions score high on
    all of them: "a person on a road" on any street camera. Taking away the video's average leaves
    what this frame adds. Within one video that changes no order. Across videos it stops one camera
    from winning everything. The average is weighted by time, because sampling keeps more frames
    where things happen.
    """
    # <=> is pgvector's cosine distance, which is 1 - cosine similarity.
    sql = """
        WITH scored AS (
            SELECT id, video_id, t_start, t_end, thumb_path,
                   1 - (embedding <=> %(vector)s) AS score
            FROM frames
            WHERE model = %(model)s
              AND (%(video_id)s::bigint IS NULL OR video_id = %(video_id)s)
        ), usual AS (
            SELECT video_id, sum(score * (t_end - t_start + 0.001)) / sum(t_end - t_start + 0.001)
                   AS score
            FROM scored GROUP BY video_id
        )
        SELECT s.video_id, s.t_start, s.t_end, s.thumb_path, s.score, s.score - u.score AS margin
        FROM scored s JOIN usual u USING (video_id)
        WHERE s.t_start >= %(after)s AND s.t_start < %(before)s
        ORDER BY margin DESC, s.id
        LIMIT %(limit)s
    """
    params = {
        "vector": vector,
        "model": model,
        "video_id": video_id,
        "limit": limit,
        "after": after,
        "before": before,
    }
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
