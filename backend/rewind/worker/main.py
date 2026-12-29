"""Background worker: python -m rewind.worker.main"""

import logging
import threading
import time
from uuid import uuid4

from rewind.config import Settings
from rewind.db.connection import connect
from rewind.pipeline import process
from rewind.vision.embedder import ClipEmbedder
from rewind.vision.tracker import Tracker
from rewind.worker.queue import LEASE_S, claim, finish, renew

log = logging.getLogger("rewind.worker")


def run_one(conn, settings: Settings, worker, embedder, tracker) -> bool:
    """Do one job if there is one. Returns whether there was."""
    job = claim(conn, worker)
    if job is None:
        return False
    job_id, video_id = job
    log.info("video %s: started", video_id)
    progress = 0.0
    stop = threading.Event()

    def on_progress(fraction: float) -> None:
        nonlocal progress
        progress = fraction

    def keep_lease() -> None:
        # Its own connection: the main one is inside a long transaction.
        with connect(settings.database_url) as beat:
            while not stop.wait(min(2, LEASE_S / 4)):
                if not renew(beat, job_id, worker, progress):
                    return

    beat_thread = threading.Thread(target=keep_lease, daemon=True)
    beat_thread.start()
    error = None
    try:
        stats = process(conn, video_id, embedder, tracker, settings, on_progress)
        log.info("video %s: done in %.0fs", video_id, stats.total_s)
    except Exception as problem:  # one bad file must not stop the worker
        log.exception("video %s: failed", video_id)
        error = f"{type(problem).__name__}: {problem}"[:500]
    finally:
        stop.set()
        beat_thread.join()
    finish(conn, job_id, worker, error)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = Settings()
    embedder = ClipEmbedder(settings.clip_model, settings.clip_weights, settings.embed_batch_size)
    tracker = Tracker(settings.yolo_weights)
    worker = uuid4()
    log.info("ready on %s", embedder.device)
    with connect(settings.database_url) as conn:
        while True:
            if not run_one(conn, settings, worker, embedder, tracker):
                time.sleep(1)


if __name__ == "__main__":
    main()
