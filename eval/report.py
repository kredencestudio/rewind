"""Boil evaluation runs down to the figures that the README and the demo show.

    python eval/report.py --test T.json --tune U.json --fixed-test A.json --fixed-tune B.json

--test and --tune are runs with the app's settings. The fixed pair embeds every sampled frame
(REWIND_SKIP_UNCHANGED=false), to show what skipping saves and what it costs in accuracy.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("test", "tune", "fixed-test", "fixed-tune"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    test, tune, fixed_test, fixed_tune = (
        json.loads(p.read_text()) for p in (args.test, args.tune, args.fixed_test, args.fixed_tune)
    )

    def both(a: dict, b: dict, field: str) -> dict:
        rows = [q["frames"][field] for r in (a, b) for q in r["questions"] if q["ranges"]]
        return {"hits": sum(rows), "n": len(rows)}

    def per_hour(field: str, a: dict = test, b: dict = tune) -> float:
        hours = a["video_hours"] + b["video_hours"]
        total = sum(r["seconds_per_video_hour"][field] * r["video_hours"] for r in (a, b))
        return total / hours

    def pooled(field: str) -> float:
        hours = test["video_hours"] + tune["video_hours"]
        return (test[field] * test["video_hours"] + tune[field] * tune["video_hours"]) / hours

    questions = test["questions"]
    order = [q for q in questions if q["type"] == "order"]
    # What a person would call right: the first result is right and was given as an answer, or
    # nothing was there and it said so. "closest frames" shown under "no match found" do not count.
    systems = {
        "clip": lambda q: q["frames"] | {"refused": False},  # always shows its best 5
        "clip_cutoff": lambda q: q["frames"],
        "rewind": lambda q: q.get("agent") or q["events"],  # the app asks the agent about order
    }

    def right(system: str, rows: list[dict]) -> dict:
        results = [(bool(q["ranges"]), systems[system](q)) for q in rows]
        good = [
            r["first_hit"] and not r["refused"] if real else r["refused"] for real, r in results
        ]
        return {"hits": sum(good), "n": len(good)}

    report = {
        "run_at": test["run_at"],
        "model": test["model"],
        "agent_model": test["agent_model"],
        "match_margin": test["match_margin"],
        "clips": len({q["video"] for r in (test, tune) for q in r["questions"]}),
        "test_clips": len({q["video"] for q in questions}),
        "video_minutes": 60 * (test["video_hours"] + tune["video_hours"]),
        "right": {
            system: {
                "all": right(system, questions),
                "absent": right(system, [q for q in questions if not q["ranges"]]),
            }
            | {
                kind: right(system, [q for q in questions if q["ranges"] and q["type"] == kind])
                for kind in ("appearance", "event", "order")
            }
            for system in systems
        },
        "wrongly_refused": {
            "hits": sum(systems["rewind"](q)["refused"] for q in questions if q["ranges"]),
            "n": sum(bool(q["ranges"]) for q in questions),
        },
        "chance_first": {
            kind: sum(q["chance_first"] for q in rows) / len(rows)
            for kind in ("appearance", "event", "order")
            if (rows := [q for q in questions if q["ranges"] and q["type"] == kind])
        },
        "bags": json.loads((Path(__file__).parent / "bag_review.json").read_text()),
        "test": test["summary"],
        "tune": tune["summary"],
        "agent_seconds": sum(q["agent"]["seconds"] for q in order) / len(order),
        "seconds_per_video_hour": {k: per_hour(k) for k in test["seconds_per_video_hour"]},
        "skipping": {
            "kept": pooled("frames_kept"),
            "yolo_ran_on": pooled("yolo_frames"),
            "embed_s": per_hour("embed frames"),
            "embed_s_fixed": per_hour("embed frames", fixed_test, fixed_tune),
            "first": both(test, tune, "first_hit"),
            "first_fixed": both(fixed_test, fixed_tune, "first_hit"),
            "top5": both(test, tune, "hit"),
            "top5_fixed": both(fixed_test, fixed_tune, "hit"),
        },
    }
    out = Path(__file__).parent / "report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
