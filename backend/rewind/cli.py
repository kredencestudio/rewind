"""Command line: rewind ingest, rewind search, rewind ask."""

import argparse
from datetime import datetime
from pathlib import Path

from rewind.config import Settings
from rewind.db.connection import connect


def main() -> None:
    parser = argparse.ArgumentParser(prog="rewind")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("ingest", help="process a video now, without the worker")
    add.add_argument("video", type=Path)
    add.add_argument("--camera", default="default", help='for example "front entrance"')
    add.add_argument(
        "--started-at",
        type=_local_time,
        help="when the recording began, for example 2026-12-29T14:00",
    )
    add.add_argument("--no-events", action="store_true", help="skip tracking, for the baseline")

    find = commands.add_parser("search", help="find the moments that match a question")
    find.add_argument("question")
    find.add_argument("--video-id", type=int, help="search one video only")

    ask = commands.add_parser("ask", help="ask the agent about order, such as before and after")
    ask.add_argument("question")
    ask.add_argument("--video-id", type=int, required=True)

    args = parser.parse_args()
    if args.command == "ingest" and not args.video.is_file():
        parser.error(f"no such file: {args.video}")
    settings = Settings()

    # Imported here because loading PyTorch takes seconds, and --help should not.
    from rewind.vision.embedder import ClipEmbedder

    embedder = ClipEmbedder(settings.clip_model, settings.clip_weights, settings.embed_batch_size)
    with connect(settings.database_url) as conn:
        if args.command == "ingest":
            _ingest(conn, embedder, settings, args)
        elif args.command == "search":
            from rewind.search.moments import answer

            result = answer(conn, embedder, args.question, settings, args.video_id)
            print(result.message)
            _show(result.moments)
            if result.closest:
                print("Closest frames, which are probably not what you asked for:")
                _show(result.closest)
        else:
            from rewind.agent.agent import Agent

            reply = Agent(conn, embedder, settings).ask(args.question, args.video_id)
            for step in reply.steps:
                print(f"- {step}")
            print(reply.text)
            _show(reply.moments)


def _ingest(conn, embedder, settings: Settings, args) -> None:
    from rewind.pipeline import process, register

    tracker = None
    if not args.no_events:
        from rewind.vision.tracker import Tracker

        tracker = Tracker(settings.yolo_weights)
    video_id = register(conn, args.video.resolve(), camera=args.camera, started_at=args.started_at)
    conn.commit()
    stats = process(conn, video_id, embedder, tracker, settings)
    print(
        f"Video {video_id}: kept {stats.frames} of {stats.sampled} frames,"
        f" {stats.total_s:.1f}s on {stats.device}"
    )


def _show(moments) -> None:
    from rewind.search.moments import offset

    for rank, m in enumerate(moments, 1):
        clock = f"  {m.clock_time:%Y-%m-%d %H:%M:%S}" if m.clock_time else ""
        margin = f"  margin {m.margin:+.3f}" if m.margin is not None else ""
        print(f"{rank}. {offset(m.t)}{clock}  {m.video_name}  {m.text}{margin}")


def _local_time(text: str) -> datetime:
    """Read a time, taking it as this computer's time zone unless it names one."""
    return datetime.fromisoformat(text).astimezone()


if __name__ == "__main__":
    main()
