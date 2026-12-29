"""Watch a video from start to finish and write down who and what moved."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import psycopg

from rewind.events.left_objects import WIDTH, Change, LeftObjectDetector, Person
from rewind.events.tracks import Track, TrackBook, near_zone, people, zone_entries
from rewind.video.change import largest_change, small_grey
from rewind.video.decode import iter_frames
from rewind.video.sampling import sample_fixed_rate
from rewind.vision.tracker import BAGS, PERSON, VEHICLES, Detection, Tracker

# Keep the detector running this long after the last movement or person.
LINGER_S = 2.0
MOTION = 3.0  # brightness change in one cell that counts as movement


@dataclass
class TrackStats:
    checked: int = 0  # frames looked at for movement
    detected: int = 0  # frames that YOLO ran on
    detect_s: float = 0.0
    total_s: float = 0.0


@dataclass
class Event:
    type: str
    t_start: float
    t_end: float
    track: int | None = None
    label: str | None = None
    box: tuple[float, float, float, float] | None = None


def watch(
    path: Path, tracker: Tracker, fps: float, on_time: Callable[[float], None] = lambda t: None
) -> tuple[list[Track], list[Event], TrackStats]:
    """Decode once, run YOLO only while something is happening, and collect tracks and events."""
    began = time.perf_counter()
    stats = TrackStats()
    book, left = TrackBook(), LeftObjectDetector()
    tracker.reset()
    changes: list[Change] = []
    seen_objects: list[tuple[float, Detection]] = []
    before, busy_until, end = None, 0.0, 0.0

    for sample in sample_fixed_rate(iter_frames(path), fps):
        t, frame = sample.t_start, sample.frame
        end = sample.t_end
        stats.checked += 1
        view = small_grey(frame)
        if before is None or largest_change(before, view) > MOTION:
            busy_until = t + LINGER_S
        before = view

        detections: list[Detection] = []
        if t <= busy_until:
            mark = time.perf_counter()
            detections = tracker.update(frame.to_ndarray(format="bgr24"))
            stats.detect_s += time.perf_counter() - mark
            stats.detected += 1
            if any(d.label == PERSON for d in detections):
                busy_until = t + LINGER_S
            seen_objects += [(t, d) for d in detections if d.label != PERSON]

        numbers = book.add(t, detections)
        height = round(WIDTH * frame.height / frame.width)
        picture = frame.reformat(width=WIDTH, height=height, format="bgr24").to_ndarray()
        here = [Person(numbers.get(d.track), d.box) for d in detections if d.label == PERSON]
        changes += left.update(t, cv2.GaussianBlur(picture, (5, 5), 0).astype(np.float32), here)
        on_time(t)

    tracks = book.finished()
    events = [_from_change(c, seen_objects, tracks) for c in _merge_twins(changes)]
    for person in people(tracks):
        # Someone already there when recording starts did not "appear", and the same at the end.
        if person.first_seen > 1:
            events.append(
                Event("person_appeared", person.first_seen, person.first_seen + 1, person.number)
            )
        if person.last_seen < end - 1:
            events.append(Event("person_gone", person.last_seen, person.last_seen, person.number))
    stats.total_s = time.perf_counter() - began
    kept = [e for e in events if e is not None]
    return tracks, sorted(kept, key=lambda e: e.t_start), stats


def _merge_twins(changes: list[Change]) -> list[Change]:
    """One bag can also darken the floor beneath it. Same person, same moment: keep the first."""
    kept: list[Change] = []
    for c in changes:
        twin = any(
            k.kind == c.kind
            and k.person == c.person
            and abs(k.t_start - c.t_start) < 10
            and abs(k.t_end - c.t_end) < 5
            for k in kept
        )
        if not twin:
            kept.append(c)
    return kept


def _from_change(
    change: Change, seen: list[tuple[float, Detection]], tracks: list[Track]
) -> Event | None:
    """Name the object using whatever YOLO saw in the same place, and drop parked vehicles."""
    votes: dict[str, float] = {}
    for t, d in seen:
        if change.t_start - 2 <= t <= change.t_end + 10 and _overlap(d.box, change.box) > 0.3:
            votes[d.label] = votes.get(d.label, 0) + d.confidence
    label = max(votes, key=votes.get) if votes else "object"
    if label in VEHICLES:
        return None
    known = {t.number for t in tracks}
    return Event(
        change.kind,
        change.t_start,
        change.t_end,
        change.person if change.person in known else None,
        label if label in BAGS else "object",
        change.box,
    )


def _overlap(a, b) -> float:
    """Intersection over union."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def store(
    conn: psycopg.Connection,
    video_id: int,
    path: Path,
    tracks: list[Track],
    events: list[Event],
    data_dir: Path,
) -> None:
    """Replace a video's tracks and events. The caller owns the transaction."""
    conn.execute("DELETE FROM events WHERE video_id = %s", (video_id,))
    conn.execute("DELETE FROM tracks WHERE video_id = %s", (video_id,))
    ids: dict[int, int] = {}
    with conn.cursor() as cur:
        for track in tracks:
            (ids[track.number],) = cur.execute(
                "INSERT INTO tracks (video_id, number, class, first_seen, last_seen)"
                " VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (video_id, track.number, track.label, track.first_seen, track.last_seen),
            ).fetchone()
            with cur.copy("COPY detections (track_id, t, box, confidence) FROM STDIN") as copy:
                for t, box, confidence in track.points:
                    copy.write_row((ids[track.number], t, list(box), confidence))

        folder = Path("events", str(video_id))
        # An object is clearest once its owner has gone. People are clearest where they are.
        stills = {
            i: e.t_end if e.type == "object_left" else e.t_start for i, e in enumerate(events)
        }
        names = _save_stills(path, stills, data_dir, folder)
        for i, e in enumerate(events):
            cur.execute(
                "INSERT INTO events"
                " (video_id, type, t_start, t_end, track_id, label, box, thumb_path)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    video_id,
                    e.type,
                    e.t_start,
                    e.t_end,
                    ids.get(e.track),
                    e.label,
                    list(e.box) if e.box else None,
                    names.get(i),
                ),
            )
    apply_zones(conn, video_id)


def apply_zones(conn: psycopg.Connection, video_id: int) -> None:
    """Work out zone events from stored tracks. Run again whenever a zone changes.

    Zones are drawn after footage exists, so this must not need the video to be processed again.
    """
    conn.execute("DELETE FROM events WHERE video_id = %s AND type = 'zone_entered'", (video_id,))
    conn.execute("UPDATE events SET zone_id = NULL WHERE video_id = %s", (video_id,))
    zones = conn.execute(
        "SELECT z.id, z.polygon FROM zones z JOIN videos v USING (camera_id) WHERE v.id = %s"
        " ORDER BY z.id",
        (video_id,),
    ).fetchall()
    if not zones:
        return
    tracks: dict[int, Track] = {}
    for track_id, number, label, t, box, confidence in conn.execute(
        "SELECT k.id, k.number, k.class, d.t, d.box, d.confidence"
        " FROM tracks k JOIN detections d ON d.track_id = k.id"
        " WHERE k.video_id = %s AND k.class = 'person' ORDER BY d.t",
        (video_id,),
    ):
        tracks.setdefault(track_id, Track(number, label)).points.append((t, box, confidence))
    objects = conn.execute(
        "SELECT id, box FROM events WHERE video_id = %s AND box IS NOT NULL", (video_id,)
    ).fetchall()
    for zone_id, polygon in zones:
        for track_id, track in tracks.items():
            for t in zone_entries(track, polygon):
                conn.execute(
                    "INSERT INTO events (video_id, type, t_start, t_end, track_id, zone_id,"
                    " thumb_path) VALUES (%(v)s, 'zone_entered', %(t)s, %(t)s + 1, %(k)s, %(z)s,"
                    " (SELECT thumb_path FROM frames WHERE video_id = %(v)s AND t_start <= %(t)s"
                    "  ORDER BY t_start DESC LIMIT 1))",
                    {"v": video_id, "t": t, "k": track_id, "z": zone_id},
                )
        for event_id, box in objects:
            if near_zone(box, polygon):
                conn.execute("UPDATE events SET zone_id = %s WHERE id = %s", (zone_id, event_id))


def _save_stills(
    path: Path, times: dict[int, float], data_dir: Path, folder: Path
) -> dict[int, str]:
    if not times:
        return {}
    (data_dir / folder).mkdir(parents=True, exist_ok=True)
    waiting = sorted(times.items(), key=lambda item: item[1])
    names: dict[int, str] = {}
    for t, frame in iter_frames(path):
        while waiting and t >= waiting[0][1]:
            key, _ = waiting.pop(0)
            image = frame.to_image()
            image.thumbnail((480, 480))
            names[key] = str(folder / f"{round(t * 1000):010d}-{key}.jpg")
            image.save(data_dir / names[key], quality=80)
        if not waiting:
            break
    return names
