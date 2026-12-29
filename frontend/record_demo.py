"""Record real answers from a running Rewind, for the demo build that needs no server.

    python frontend/record_demo.py --queries eval/queries.jsonl --report eval/report.json
    cd frontend && npm run build:demo

Everything in the demo comes from here: nothing is written by hand except the list of questions.
"""

import argparse
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from PIL import Image

OUT = Path(__file__).parent / "public" / "demo"
# Shown as buttons. A name picks one recording to ask about; None asks all of them.
SUGGESTED = [
    ("when did someone leave a bag?", None),
    ("a person with a pink umbrella", None),
    ("a purple bag", None),
    ("who walked past after the bag was left?", "pavement-2.avi"),
    ("what happened right before the bag was left?", "corridor.avi"),
    ("someone picks up the bag and takes it", None),
    ("someone enters the glass doors", None),
    ("a red car", "entrance-night-1.avi"),
]


def pack(pictures: dict[str, Image.Image]) -> dict[str, list[int]]:
    """Put all the small pictures on one sheet, so the demo is a few files and not hundreds."""
    columns, width, height = 12, 264, 200
    sheet = Image.new("RGB", (columns * width, (len(pictures) // columns + 1) * height))
    places = {}
    for n, (url, picture) in enumerate(pictures.items()):
        picture.thumbnail((width, height))
        x, y = n % columns * width, n // columns * height
        sheet.paste(picture, (x, y))
        places[url] = [x, y, picture.width, picture.height]
    sheet.save(OUT / "pictures.jpg", quality=82)
    return places


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    def get(path: str, body: dict | None = None) -> bytes:
        data = json.dumps(body).encode() if body else None
        request = urllib.request.Request(
            args.api + path, data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            return response.read()

    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    pictures: dict[str, Image.Image] = {}

    def fetch_picture(moment: dict) -> None:
        url = moment["thumb_url"]
        if url and url not in pictures:
            pictures[url] = Image.open(io.BytesIO(get(url)))

    videos = [v for v in json.loads(get("/api/videos")) if v["status"] == "ready"]
    ids = {v["name"]: v["id"] for v in videos}
    events, zones = {}, {}
    for v in videos:
        (OUT / f"{v['id']}.mp4").write_bytes(get(f"/api/videos/{v['id']}/file"))
        events[v["id"]] = json.loads(get(f"/api/videos/{v['id']}/events"))
        zones[v["camera_id"]] = json.loads(get(f"/api/cameras/{v['camera_id']}/zones"))
        v.pop("ingest_stats")

    labelled = [json.loads(line) for line in args.queries.read_text().splitlines()]
    wanted = [(q, ids[name] if name else None) for q, name in SUGGESTED]
    wanted += [(q["question"], ids[q["video"]]) for q in labelled]
    # Without a chosen recording as well, since that is what someone typing will do first.
    wanted += [(q["question"], None) for q in labelled]
    answers = []
    for question, video_id in dict.fromkeys(wanted):
        answer = json.loads(get("/api/ask", {"question": question, "video_id": video_id}))
        for part in ("moments", "closest"):
            for moment in answer[part]:
                fetch_picture(moment)
        answers.append({"question": question, "video_id": video_id, "answer": answer})
        print(f"{len(answers)} {answer['mode']} {question}", file=sys.stderr, flush=True)

    recording = {
        "videos": videos,
        "events": events,
        "zones": zones,
        "answers": answers,
        "suggestions": [
            {"question": q, "video_id": ids[name] if name else None} for q, name in SUGGESTED
        ],
        "pictures": pack(pictures),
        "report": json.loads(args.report.read_text()),
    }
    (OUT / "recording.json").write_text(json.dumps(recording))


if __name__ == "__main__":
    main()
