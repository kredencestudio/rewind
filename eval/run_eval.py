"""Score search against hand-labelled questions and save the result.

    python eval/run_eval.py eval/queries.jsonl --split test

A question counts as a hit when at least one of the 5 returned timestamps falls inside a labelled
range, allowing 2 seconds either side. Questions with no ranges have no answer in the footage: they
are left out of accuracy, and their best scores are saved for tuning the stage 3 cut-off.
"""

import argparse
import json
import math
import platform
from datetime import UTC, datetime
from pathlib import Path

from rewind.config import REPO_ROOT, Settings
from rewind.db.connection import connect
from rewind.search.frames import ranked_frames, search
from rewind.vision.embedder import ClipEmbedder

TOLERANCE_S = 2.0
TYPES = {"appearance", "event", "order"}
SPLITS = {"tune", "test"}


def is_hit(times: list[float], ranges: list[list[float]]) -> bool:
    return any(
        a - TOLERANCE_S <= t <= b + TOLERANCE_S for t in times for a, b in ranges
    )


def chance_of_hit(ranges: list[list[float]], duration_s: float, k: int) -> float:
    """Probability that k timestamps picked at random would count as a hit."""
    covered, reached = 0.0, 0.0
    for a, b in sorted(ranges):
        a, b = max(a - TOLERANCE_S, reached), min(b + TOLERANCE_S, duration_s)
        if b > a:
            covered += b - a
            reached = b
    return 1 - (1 - covered / duration_s) ** k


def interval_95(hits: int, n: int) -> tuple[float, float]:
    """Wilson interval: the range of true accuracies this score is consistent with."""
    z = 1.96
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load_queries(path: Path, split: str) -> list[dict]:
    queries, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        bad_range = any(len(r) != 2 or not 0 <= r[0] <= r[1] for r in q["ranges"])
        if (
            q["type"] not in TYPES
            or q["split"] not in SPLITS
            or q["id"] in seen
            or bad_range
        ):
            raise SystemExit(
                f"{path}:{number}: bad type, split or range, or a repeated id"
            )
        seen.add(q["id"])
        if split in ("all", q["split"]):
            queries.append(q)
    return queries


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    low, high = interval_95(hits, n)
    return {
        "questions": n,
        "top5_accuracy": hits / n,
        "interval_95": [low, high],
        "top5_accuracy_unmerged": sum(r["hit_unmerged"] for r in rows) / n,
        "chance": sum(r["chance"] for r in rows) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("queries", type=Path)
    parser.add_argument("--split", choices=["tune", "test", "all"], default="tune")
    args = parser.parse_args()

    settings = Settings()
    queries = load_queries(args.queries, args.split)
    if not queries:
        raise SystemExit(f"no questions in split {args.split!r}")

    rows = []
    videos = {}
    with connect(settings.database_url) as conn:
        embedder = ClipEmbedder(settings.clip_model, settings.clip_weights)
        for video_id, path, duration_s, stats in conn.execute(
            "SELECT id, path, duration_s, ingest_stats FROM videos v WHERE status = 'ready'"
            " AND EXISTS (SELECT 1 FROM frames WHERE video_id = v.id AND model = %s)",
            (embedder.name,),
        ).fetchall():
            name = Path(path).name
            if name in videos:
                raise SystemExit(f"two ingested videos are called {name}: rename one")
            videos[name] = (video_id, duration_s, stats)

        missing = sorted({q["video"] for q in queries} - videos.keys())
        if missing:
            raise SystemExit(f"not ingested with {embedder.name}: {', '.join(missing)}")

        for q in queries:
            video_id, duration_s, _ = videos[q["video"]]
            vector = embedder.embed_text(q["question"])
            unmerged = ranked_frames(
                conn, vector, embedder.name, settings.top_k, video_id
            )
            merged = search(
                conn,
                vector,
                embedder.name,
                k=settings.top_k,
                gap_s=settings.merge_gap_s,
                video_id=video_id,
            )
            rows.append(
                {
                    **q,
                    "returned": [round(h.t, 2) for h in merged],
                    "best_score": merged[0].score,
                    "hit": is_hit([h.t for h in merged], q["ranges"]),
                    "hit_unmerged": is_hit([h.t for h in unmerged], q["ranges"]),
                    "chance": chance_of_hit(q["ranges"], duration_s, settings.top_k),
                }
            )

    answerable = [r for r in rows if r["ranges"]]
    used = {q["video"]: videos[q["video"]] for q in queries}
    hours = sum(v[1] for v in used.values()) / 3600
    now = datetime.now(UTC)
    result = {
        "run_at": now.isoformat(timespec="seconds"),
        "split": args.split,
        "model": embedder.name,
        "sample_fps": settings.sample_fps,
        "merge_gap_s": settings.merge_gap_s,
        "machine": f"{platform.processor() or platform.machine()}, {embedder.device}",
        "overall": summarise(answerable) if answerable else None,
        "by_type": {
            kind: summarise(group)
            for kind in sorted(TYPES)
            if (group := [r for r in answerable if r["type"] == kind])
        },
        "processing_s_per_video_hour": {
            part: sum(v[2][part] for v in used.values()) / hours
            for part in ("total_s", "decode_s", "embed_s", "store_s")
        },
        "questions": rows,
    }
    out = REPO_ROOT / "eval" / "results" / f"{now:%Y%m%d-%H%M%S}-{args.split}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for name, s in {"overall": result["overall"], **result["by_type"]}.items():
        if s:
            print(
                f"{name:<11} {s['top5_accuracy']:.0%} of {s['questions']}"
                f"  (95% interval {s['interval_95'][0]:.0%} to {s['interval_95'][1]:.0%},"
                f" unmerged {s['top5_accuracy_unmerged']:.0%}, chance {s['chance']:.0%})"
            )
    print(
        f"processing  {result['processing_s_per_video_hour']['total_s']:.0f}s per hour of video"
    )
    print(f"saved       {out}")


if __name__ == "__main__":
    main()
