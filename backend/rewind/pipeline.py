"""Turn one video file into searchable frames, tracks and events.

Knows nothing about the command line or the job queue. Both call `process`.
"""

import hashlib
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from rewind.config import Settings
from rewind.events.analyse import TrackStats, store, watch
from rewind.video.change import largest_change, small_grey
from rewind.video.decode import iter_frames
from rewind.video.playback import browser_can_play, write_browser_copy
from rewind.video.sampling import Sample, drop_unchanged, sample_fixed_rate
from rewind.vision.embedder import ClipEmbedder
from rewind.vision.tracker import Tracker

THUMB_WIDTH = 480


@dataclass
class IngestStats:
    """Where the time went, in seconds, and how many frames were kept."""

    sampled: int = 0  # frames before skipping unchanged ones
    frames: int = 0  # frames embedded
    decode_s: float = 0.0
    embed_s: float = 0.0
    store_s: float = 0.0
    frames_s: float = 0.0  # the three above and their overhead
    playback_s: float = 0.0
    total_s: float = 0.0
    device: str = ""
    tracking: TrackStats = field(default_factory=TrackStats)


def register(
    conn: psycopg.Connection,
    path: Path,
    *,
    camera: str,
    name: str | None = None,
    started_at: datetime | None = None,
    digest: str | None = None,
    status: str = "queued",
) -> int:
    """Record a video. The same file always gives the same id, whatever it is called."""
    if digest is None:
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
            "INSERT INTO videos (camera_id, sha256, path, name, started_at, duration_s, status)"
            " VALUES (%s, %s, %s, %s, %s, 0, %s)"
            " ON CONFLICT (sha256) DO UPDATE SET camera_id = excluded.camera_id,"
            " path = excluded.path, name = excluded.name,"
            # Uploading a file again must not disturb results that exist or work under way.
            " status = CASE videos.status WHEN 'failed' THEN excluded.status"
            " ELSE videos.status END,"
            " started_at = COALESCE(excluded.started_at, videos.started_at)"
            " RETURNING id",
            (camera_id, digest, str(path), name or path.name, started_at, status),
        ).fetchone()
    return video_id


def process(
    conn: psycopg.Connection,
    video_id: int,
    embedder: ClipEmbedder,
    tracker: Tracker | None,
    settings: Settings,
    on_progress: Callable[[float], None] = lambda fraction: None,
) -> IngestStats:
    """Do all the work for a registered video. Safe to run again: it replaces earlier results.

    Results are written in one transaction at the end of each part, so a crash leaves the old
    results or the new ones and never a mixture.
    """
    began = time.perf_counter()
    path = Path(conn.execute("SELECT path FROM videos WHERE id = %s", (video_id,)).fetchone()[0])
    conn.execute("UPDATE videos SET status = 'processing' WHERE id = %s", (video_id,))
    conn.commit()
    try:
        stats, duration = _embed_frames(
            conn, video_id, path, embedder, settings, lambda f: on_progress(0.3 * f)
        )
        if tracker is not None:
            tracks, events, stats.tracking = watch(
                path,
                tracker,
                settings.track_fps,
                lambda t: on_progress(0.3 + 0.6 * t / max(duration, 1)),
            )
            with conn.transaction():
                store(conn, video_id, path, tracks, events, settings.data_dir)

        mark = time.perf_counter()
        playback = None
        if not browser_can_play(path):
            playback = Path("playback", f"{video_id}.mp4")
            (settings.data_dir / "playback").mkdir(parents=True, exist_ok=True)
            write_browser_copy(path, settings.data_dir / playback)
        stats.playback_s = time.perf_counter() - mark
        stats.total_s = time.perf_counter() - began
        conn.execute(
            "UPDATE videos SET status = 'ready', ingest_stats = %s, playback_path = %s"
            " WHERE id = %s",
            (Jsonb(asdict(stats)), str(playback) if playback else None, video_id),
        )
        conn.commit()
    except BaseException:
        conn.rollback()
        conn.execute("UPDATE videos SET status = 'failed' WHERE id = %s", (video_id,))
        conn.commit()
        raise
    return stats


def _embed_frames(
    conn: psycopg.Connection,
    video_id: int,
    path: Path,
    embedder: ClipEmbedder,
    settings: Settings,
    on_progress: Callable[[float], None],
) -> tuple[IngestStats, float]:
    began = time.perf_counter()
    stats = IngestStats(device=embedder.device)
    # One folder per model: two models' frames of one video must not overwrite each other.
    thumbs = Path("thumbs", str(video_id), embedder.name.replace("/", "_"))
    (settings.data_dir / thumbs).mkdir(parents=True, exist_ok=True)

    def counted(samples):
        for sample in samples:
            stats.sampled += 1
            yield sample

    samples = counted(sample_fixed_rate(iter_frames(path), settings.sample_fps))
    if settings.skip_unchanged:
        samples = drop_unchanged(
            samples, small_grey, largest_change, settings.change_threshold, settings.max_gap_s
        )
    duration = 0.0
    with conn.transaction():
        conn.execute(
            "DELETE FROM frames WHERE video_id = %s AND model = %s", (video_id, embedder.name)
        )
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
                image.save(settings.data_dir / thumb, quality=80)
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
            on_progress(0.5)  # the length is not known until the end of the first pass

        if stats.frames == 0:
            raise ValueError(f"{path.name} contains no readable frames")
        conn.execute("UPDATE videos SET duration_s = %s WHERE id = %s", (duration, video_id))
    stats.frames_s = time.perf_counter() - began
    return stats, duration


def _next_batch(samples, size: int) -> list[Sample]:
    """Take up to `size` samples as RGB images. Never holds more than one batch in memory."""
    batch = []
    for sample in samples:
        batch.append(Sample(sample.t_start, sample.t_end, sample.frame.to_image()))
        if len(batch) == size:
            break
    return batch
