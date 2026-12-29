"""Score Rewind against hand-labelled questions and save the result.

    python eval/run_eval.py eval/queries.jsonl --split test --agent

Compares systems on the same questions:

    frames   CLIP only: the 5 frames that look most like the question
    events   what the app does: stored events first, then frames
    agent    the local language model with tools, on order questions only (--agent)

A question is a hit when at least one of the 5 returned moments starts inside a labelled range,
allowing 2 seconds either side. A question with no ranges has no answer in the footage, and the
right response is "no match found".
"""

import argparse
import json
import math
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

from rewind.agent.agent import Agent, AgentUnavailable
from rewind.config import REPO_ROOT, Settings
from rewind.db.connection import connect
from rewind.search.frames import ranked_frames, search
from rewind.search.moments import answer
from rewind.vision.embedder import ClipEmbedder

TOLERANCE_S = 2.0
TYPES = ("appearance", "event", "order")
SPLITS = ("tune", "test")


def is_hit(times: list[float], ranges: list[list[float]]) -> bool:
    return any(a - TOLERANCE_S <= t <= b + TOLERANCE_S for t in times for a, b in ranges)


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
        if q["type"] not in TYPES or q["split"] not in SPLITS or q["id"] in seen or bad_range:
            raise SystemExit(f"{path}:{number}: bad type, split or range, or a repeated id")
        seen.add(q["id"])
        if split in ("all", q["split"]):
            queries.append(q)
    return queries


def share(rows: list[dict], system: str, field: str) -> dict | None:
    values = [r[system][field] for r in rows if system in r]
    if not values:
        return None
    n, hits = len(values), sum(values)
    return {
        "n": n,
        "hits": hits,
        "share": hits / n,
        "interval_95": interval_95(hits, n),
    }


def summarise(rows: list[dict], systems: list[str]) -> dict:
    answerable = [r for r in rows if r["ranges"]]
    empty = [r for r in rows if not r["ranges"]]
    out = {
        "chance": sum(r["chance"] for r in answerable) / max(1, len(answerable)),
        "chance_first": sum(r["chance_first"] for r in answerable) / max(1, len(answerable)),
    }
    for system in systems:
        out[system] = {
            "top5": share(answerable, system, "hit"),
            "first": share(answerable, system, "first_hit"),
            "wrongly_refused": share(answerable, system, "refused"),
            "rightly_refused": share(empty, system, "refused"),
            "by_type": {
                t: share([r for r in answerable if r["type"] == t], system, "hit") for t in TYPES
            },
            "first_by_type": {
                t: share([r for r in answerable if r["type"] == t], system, "first_hit")
                for t in TYPES
            },
        }
    return out


def score(times: list[float], found: bool, ranges: list[list[float]]) -> dict:
    return {
        "times": [round(t, 1) for t in times],
        "hit": is_hit(times, ranges),
        "first_hit": is_hit(times[:1], ranges),
        "refused": not found,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("queries", type=Path)
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="tune")
    parser.add_argument("--agent", action="store_true", help="also ask the agent (slow)")
    args = parser.parse_args()

    settings = Settings()
    k, gap = settings.top_k, settings.merge_gap_s
    queries = load_queries(args.queries, args.split)
    rows = []
    videos = {}
    with connect(settings.database_url) as conn:
        embedder = ClipEmbedder(settings.clip_model, settings.clip_weights)
        for video_id, name, duration_s, stats in conn.execute(
            "SELECT id, name, duration_s, ingest_stats FROM videos v WHERE status = 'ready'"
            " AND EXISTS (SELECT 1 FROM frames WHERE video_id = v.id AND model = %s)",
            (embedder.name,),
        ).fetchall():
            if name in videos:
                raise SystemExit(f"two ingested videos are called {name}: rename one")
            videos[name] = (video_id, duration_s, stats)
        missing = sorted({q["video"] for q in queries} - videos.keys())
        if missing:
            raise SystemExit(f"not ingested with {embedder.name}: {', '.join(missing)}")

        for q in queries:
            video_id, duration_s, _ = videos[q["video"]]
            vector = embedder.embed_text(q["question"])
            row = {
                **q,
                "chance": chance_of_hit(q["ranges"], duration_s, k),
                "chance_first": chance_of_hit(q["ranges"], duration_s, 1),
            }
            hits = search(conn, vector, embedder.name, k=k, gap_s=gap, video_id=video_id)
            row["margin"] = hits[0].margin
            row["frames"] = score(
                [h.t for h in hits],
                hits[0].margin >= settings.match_margin,
                q["ranges"],
            )
            raw = ranked_frames(conn, vector, embedder.name, k, video_id)
            row["unmerged_hit"] = is_hit([h.t for h in raw], q["ranges"])

            result = answer(conn, embedder, q["question"], settings, video_id)
            shown = (result.moments + result.closest)[:k]
            row["events"] = score([m.t for m in shown], result.found, q["ranges"])

            if args.agent and q["type"] == "order":
                began = time.perf_counter()
                try:
                    reply = Agent(conn, embedder, settings).ask(q["question"], video_id)
                    row["agent"] = score([m.t for m in reply.moments], reply.found, q["ranges"])
                    row["agent"] |= {"text": reply.text, "steps": reply.steps}
                except AgentUnavailable as error:
                    row["agent"] = score([], False, q["ranges"]) | {"text": f"({error})"}
                row["agent"]["seconds"] = round(time.perf_counter() - began, 1)
                print(
                    f"{q['id']} {row['agent']['seconds']}s {row['agent']['text']}",
                    flush=True,
                )
            rows.append(row)

    systems = ["frames", "events"] + (["agent"] if args.agent else [])
    used = {q["video"]: videos[q["video"]] for q in queries}
    hours = sum(v[1] for v in used.values()) / 3600
    stats = [v[2] for v in used.values()]

    def tracked(field: str) -> float:
        return sum((s["tracking"] or {}).get(field, 0) for s in stats)

    now = datetime.now(UTC)
    result = {
        "run_at": now.isoformat(timespec="seconds"),
        "split": args.split,
        "model": embedder.name,
        "agent_model": settings.agent_model if args.agent else None,
        "match_margin": settings.match_margin,
        "machine": f"{platform.machine()}, {embedder.device}",
        "summary": summarise(rows, systems),
        "seconds_per_video_hour": {
            "find frames": sum(s["decode_s"] + s["store_s"] for s in stats) / hours,
            "embed frames": sum(s["embed_s"] for s in stats) / hours,
            "track and find events": sum(s["tracking"]["total_s"] for s in stats) / hours,
            "browser copy": sum(s["playback_s"] for s in stats) / hours,
            "total": sum(s["total_s"] for s in stats) / hours,
        },
        "video_hours": hours,
        "yolo_frames": tracked("detected") / max(1, tracked("checked")),
        "frames_kept": sum(s["frames"] for s in stats) / sum(s["sampled"] for s in stats),
        "questions": rows,
    }
    out = REPO_ROOT / "eval" / "results" / f"{now:%Y%m%d-%H%M%S}-{args.split}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    summary = result["summary"]
    print(f"chance    top 5 {summary['chance']:.0%}, first {summary['chance_first']:.0%}")
    for system in systems:
        s = summary[system]
        parts = []
        for name in ("top5", "first", "rightly_refused", "wrongly_refused"):
            if s[name]:
                parts.append(f"{name} {s[name]['hits']}/{s[name]['n']}")
        types = " ".join(f"{t} {v['hits']}/{v['n']}" for t, v in s["by_type"].items() if v)
        print(f"{system:<9} {', '.join(parts)}\n          top5 by type: {types}")
    print(f"kept      {result['frames_kept']:.0%} of sampled frames")
    print(f"time      {result['seconds_per_video_hour']['total']:.0f}s per hour of video")
    print(f"saved     {out}")


if __name__ == "__main__":
    main()
