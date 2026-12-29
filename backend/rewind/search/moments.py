"""Answer a question from stored events and frames, or say that nothing matches."""

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import psycopg

from rewind.config import Settings
from rewind.search.frames import search
from rewind.search.intent import read_intent
from rewind.vision.embedder import ClipEmbedder

NOTHING_HERE = "No match found."


@dataclass
class Moment:
    kind: str  # "event" or "frame"
    video_id: int
    video_name: str
    camera: str
    t: float
    t_end: float
    clock_time: datetime | None
    text: str
    thumb_path: str | None
    event_id: int | None = None
    event_type: str | None = None
    box: list[float] | None = None
    score: float | None = None
    margin: float | None = None


@dataclass
class Result:
    found: bool
    message: str
    moments: list[Moment]
    # The nearest frames when nothing was good enough. Shown apart, never as an answer.
    closest: list[Moment] = field(default_factory=list)


def answer(
    conn: psycopg.Connection,
    embedder: ClipEmbedder,
    question: str,
    settings: Settings,
    video_id: int | None = None,
) -> Result:
    intent = read_intent(question)
    vector = embedder.embed_text(question)
    k, gap = settings.top_k, settings.merge_gap_s
    hits = search(conn, vector, embedder.name, k=k, gap_s=gap, video_id=video_id)
    frames = frame_moments(conn, hits)
    good = [m for m in frames if m.margin >= settings.match_margin]

    if intent.event_type:
        zone = _zone_in(conn, question, video_id)
        event_type = intent.event_type
        if zone and event_type == "person_appeared":
            event_type = "zone_entered"
        found = events(conn, video_id=video_id, types=[event_type], zone=zone)
        if found:
            message = _count(len(found), "event")
            if len(found) > k:
                message += f" These {k} look most like your question."
            return Result(True, message, _by_looks(conn, found, vector, embedder.name)[:k])
        # The event log is the authority on events. A frame that merely looks like the question
        # is not evidence that it happened.
        place = f' at "{zone}"' if zone else ""
        return Result(False, f"No match found. No such event was recorded{place}.", [], frames)

    if good:
        return Result(True, _count(len(good), "moment"), good)
    return Result(False, NOTHING_HERE, [], frames)


def events(
    conn: psycopg.Connection,
    *,
    video_id: int | None = None,
    types: list[str] | None = None,
    zone: str | None = None,
    after: float = 0,
    before: float = float("inf"),
    limit: int = 500,
) -> list[Moment]:
    """Stored events in time order."""
    rows = conn.execute(
        "SELECT e.video_id, v.name, c.name, e.t_start, e.t_end, v.started_at, e.type, k.number,"
        " e.label, z.name, e.thumb_path, e.id, e.box"
        " FROM events e JOIN videos v ON v.id = e.video_id JOIN cameras c ON c.id = v.camera_id"
        " LEFT JOIN tracks k ON k.id = e.track_id LEFT JOIN zones z ON z.id = e.zone_id"
        " WHERE (%(video_id)s::bigint IS NULL OR e.video_id = %(video_id)s)"
        " AND (%(types)s::text[] IS NULL OR e.type = ANY(%(types)s))"
        " AND (%(zone)s::text IS NULL OR z.name = %(zone)s)"
        " AND e.t_start >= %(after)s AND e.t_start < %(before)s"
        " ORDER BY e.video_id, e.t_start, e.id LIMIT %(limit)s",
        {
            "video_id": video_id,
            "types": types,
            "zone": zone,
            "after": after,
            "before": before,
            "limit": limit,
        },
    ).fetchall()
    return [
        Moment(
            kind="event",
            video_id=row[0],
            video_name=row[1],
            camera=row[2],
            t=row[3],
            t_end=row[4],
            clock_time=_clock(row[5], row[3]),
            text=describe(row[6], row[7], row[8], row[9], row[3], row[4]),
            thumb_path=row[10],
            event_id=row[11],
            event_type=row[6],
            box=row[12],
        )
        for row in rows
    ]


def frame_moments(conn: psycopg.Connection, hits) -> list[Moment]:
    videos = {
        row[0]: row[1:]
        for row in conn.execute(
            "SELECT v.id, v.name, c.name, v.started_at FROM videos v"
            " JOIN cameras c ON c.id = v.camera_id WHERE v.id = ANY(%s)",
            ([h.video_id for h in hits],),
        )
    }
    return [
        Moment(
            kind="frame",
            video_id=h.video_id,
            video_name=videos[h.video_id][0],
            camera=videos[h.video_id][1],
            t=h.t,
            t_end=h.t_end,
            clock_time=_clock(videos[h.video_id][2], h.t),
            text="Looks like your question",
            thumb_path=h.thumb_path,
            score=h.score,
            margin=h.margin,
        )
        for h in hits
    ]


def describe(
    event_type: str,
    person: int | None,
    label: str | None,
    zone: str | None,
    start: float,
    end: float,
) -> str:
    who = f"Person {person}" if person else "Someone"
    thing = {"object": "an object"}.get(label or "object", f"a {label}")
    match event_type:
        case "object_left":
            near = f' near "{zone}"' if zone else ""
            return f"{who} left {thing}{near}, and was gone from it by {offset(end)}"
        case "object_removed":
            near = f' near "{zone}"' if zone else ""
            return f"{who} took {thing}{near}"
        case "zone_entered":
            return f'{who} entered "{zone}"'
        case "person_appeared":
            return f"{who} came into view"
        case _:
            return f"{who} went out of view"


def offset(seconds: float) -> str:
    whole = int(seconds)
    if whole >= 3600:
        return f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}"
    return f"{whole // 60}:{whole % 60:02d}"


def _by_looks(conn: psycopg.Connection, found: list[Moment], vector, model: str) -> list[Moment]:
    """Order events by how well the picture at that time fits the rest of the question.

    "A person in red comes in" and "a person comes in" are the same event type. The colour is only
    in the picture.
    """
    if len(found) < 2:
        return found
    scores = {}
    for m in found:
        row = conn.execute(
            "SELECT 1 - (embedding <=> %s) FROM frames WHERE video_id = %s AND model = %s"
            " AND t_start <= %s ORDER BY t_start DESC LIMIT 1",
            (vector, m.video_id, model, m.t_end),
        ).fetchone()
        scores[m.event_id] = row[0] if row else 0
    return sorted(found, key=lambda m: -scores[m.event_id])


def _zone_in(conn: psycopg.Connection, question: str, video_id: int | None) -> str | None:
    """The name of a drawn zone that the question mentions."""
    names = conn.execute(
        "SELECT DISTINCT z.name FROM zones z JOIN videos v USING (camera_id)"
        " WHERE %(v)s::bigint IS NULL OR v.id = %(v)s",
        {"v": video_id},
    ).fetchall()
    words = question.lower()
    # Longest first, so "back door" wins over "door".
    for (name,) in sorted(names, key=lambda n: -len(n[0])):
        if name.lower() in words:
            return name
    return None


def _clock(started_at: datetime | None, t: float) -> datetime | None:
    return started_at + timedelta(seconds=t) if started_at else None


def _count(n: int, word: str) -> str:
    return f"Found {n} matching {word}{'' if n == 1 else 's'}."
