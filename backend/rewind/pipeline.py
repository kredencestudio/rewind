"""Turn one video file into searchable frames.

Knows nothing about the command line or a job queue, so stage 2's worker can call it unchanged.
"""

import hashlib
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from rewind.video.decode import iter_frames
from rewind.video.sampling import Sample, sample_fixed_rate
from rewind.vision.embedder import ClipEmbedder

THUMB_WIDTH = 480


@dataclass
class IngestStats:
    """Where the time went. Seconds, except frames."""

    frames: int = 0
    decode_s: float = 0.0
    embed_s: float = 0.0
    store_s: float = 0.0
    total_s: float = 0.0
    device: str = ""


def ingest(
    conn: psycopg.Connection,
    embedder: ClipEmbedder,
    path: Path,
    *,
    camera: str,
    data_dir: Path,
    fps: float,
    started_at: datetime | None = None,
) -> tuple[int, IngestStats]:
    """Sample, embed and store a video. Running it again replaces that video's frames.

    Frames are written in one transaction, so a crash leaves either the old set or the new one.
    """
    began = time.perf_counter()
    path = path.resolve(strict=True)
    video_id = _register(conn, path, camera, started_at)
    stats = IngestStats(device=embedder.device)
    # One folder per model: two models' frames of one video must not overwrite each other.
    thumbs = Path("thumbs", str(video_id), embedder.name.replace("/", "_"))
    (data_dir / thumbs).mkdir(parents=True, exist_ok=True)

    try:
        with conn.transaction():
            conn.execute(
                "DELETE FROM frames WHERE video_id = %s AND model = %s", (video_id, embedder.name)
            )
            samples = sample_fixed_rate(iter_frames(path), fps)
            duration = 0.0
            while True:
                mark = time.perf_counter()
                batch = _next_batch(samples, embedder.batch_size)
                stats.decode_s += time.perf_counter() - mark
                if not batch:
                    break

                mark = time.perf_counter()
                vectors = embedder.embed_images([s.frame for s in batch])
                stats.embed_s += time.perf_counter() - mark

                mark = time.perf_counter()
                rows = []
                for sample, vector in zip(batch, vectors, strict=True):
                    thumb = thumbs / f"{round(sample.t_start * 1000):010d}.jpg"
                    image = sample.frame.copy()
                    image.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
                    image.save(data_dir / thumb, quality=80)
                    rows.append(
                        (video_id, sample.t_start, sample.t_end, str(thumb), embedder.name, vector)
                    )
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO frames"
                        " (video_id, t_start, t_end, thumb_path, model, embedding)"
                        " VALUES (%s, %s, %s, %s, %s, %s)",
                        rows,
                    )
                stats.store_s += time.perf_counter() - mark
                stats.frames += len(batch)
                duration = batch[-1].t_end

            if stats.frames == 0:
                raise ValueError(f"{path} contains no readable frames")
            stats.total_s = time.perf_counter() - began
            conn.execute(
                "UPDATE videos SET status = 'ready', duration_s = %s, ingest_stats = %s"
                " WHERE id = %s",
                (duration, Jsonb(asdict(stats)), video_id),
            )
        conn.commit()
    except BaseException:
        conn.rollback()
        conn.execute("UPDATE videos SET status = 'failed' WHERE id = %s", (video_id,))
        conn.commit()
        raise
    return video_id, stats


def _register(
    conn: psycopg.Connection, path: Path, camera: str, started_at: datetime | None
) -> int:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    with conn.transaction():
        # DO UPDATE rather than DO NOTHING, because only an updated row is returned.
        (camera_id,) = conn.execute(
            "INSERT INTO cameras (name) VALUES (%s)"
            " ON CONFLICT (name) DO UPDATE SET name = excluded.name RETURNING id",
            (camera,),
        ).fetchone()
        (video_id,) = conn.execute(
            "INSERT INTO videos (camera_id, sha256, path, started_at, duration_s, status)"
            " VALUES (%s, %s, %s, %s, 0, 'processing')"
            " ON CONFLICT (sha256) DO UPDATE SET camera_id = excluded.camera_id,"
            " path = excluded.path, status = 'processing',"
            " started_at = COALESCE(excluded.started_at, videos.started_at)"
            " RETURNING id",
            (camera_id, digest, str(path), started_at),
        ).fetchone()
    conn.commit()
    return video_id


def _next_batch(samples, size: int) -> list[Sample]:
    """Take up to `size` samples as RGB images. Never holds more than one batch in memory."""
    batch = []
    for sample in samples:
        batch.append(Sample(sample.t_start, sample.t_end, sample.frame.to_image()))
        if len(batch) == size:
            break
    return batch
