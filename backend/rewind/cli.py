"""Command line: rewind ingest, rewind search."""

import argparse
from datetime import datetime
from pathlib import Path

from rewind.config import Settings
from rewind.db.connection import connect
from rewind.pipeline import ingest
from rewind.search.frames import search
from rewind.vision.embedder import ClipEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(prog="rewind")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("ingest", help="make a video searchable")
    add.add_argument("video", type=Path)
    add.add_argument("--camera", default="default", help='for example "front entrance"')
    add.add_argument(
        "--started-at",
        type=_local_time,
        help="when the recording began, for example 2026-12-29T14:00",
    )

    find = commands.add_parser("search", help="find the moments that match a question")
    find.add_argument("question")
    find.add_argument("--video-id", type=int, help="search one video only")

    args = parser.parse_args()
    settings = Settings()
    if args.command == "ingest" and not args.video.is_file():
        parser.error(f"no such file: {args.video}")

    with connect(settings.database_url) as conn:
        embedder = ClipEmbedder(
            settings.clip_model, settings.clip_weights, settings.embed_batch_size
        )
        if args.command == "ingest":
            video_id, stats = ingest(
                conn,
                embedder,
                args.video,
                camera=args.camera,
                data_dir=settings.data_dir,
                fps=settings.sample_fps,
                started_at=args.started_at,
            )
            print(
                f"Video {video_id}: {stats.frames} frames in {stats.total_s:.1f}s on "
                f"{stats.device} (decode {stats.decode_s:.1f}s, embed {stats.embed_s:.1f}s, "
                f"store {stats.store_s:.1f}s)"
            )
        else:
            moments = search(
                conn,
                embedder.embed_text(args.question),
                embedder.name,
                k=settings.top_k,
                gap_s=settings.merge_gap_s,
                video_id=args.video_id,
            )
            if not moments:
                print("Nothing to search yet. Run: rewind ingest <video>")
            for rank, hit in enumerate(moments, 1):
                clock = f"  {hit.clock_time:%Y-%m-%d %H:%M:%S}" if hit.clock_time else ""
                print(f"{rank}. {_offset(hit.t)}{clock}  {hit.camera}  score {hit.score:.3f}")
                print(f"   {hit.video_path}")
                print(f"   {settings.data_dir / hit.thumb_path}")


def _local_time(text: str) -> datetime:
    """Read a time, taking it as this computer's time zone unless it names one."""
    return datetime.fromisoformat(text).astimezone()


def _offset(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"


if __name__ == "__main__":
    main()
