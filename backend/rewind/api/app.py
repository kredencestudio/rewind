"""HTTP API: uvicorn rewind.api.app:app

There is no login. It is meant to run on the user's own machine, and docker-compose.yml publishes it
on localhost only.
"""

import hashlib
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import av
import psycopg
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field, field_validator

from rewind.agent.agent import Agent, AgentUnavailable
from rewind.config import REPO_ROOT, Settings
from rewind.db.connection import connect
from rewind.events.analyse import apply_zones
from rewind.pipeline import register
from rewind.search.intent import read_intent
from rewind.search.moments import Moment, answer, events
from rewind.vision.embedder import ClipEmbedder
from rewind.worker.queue import enqueue

FRONTEND = REPO_ROOT / "frontend" / "dist"
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".ts", ".mpg", ".mpeg"}


def create_app(settings: Settings | None = None, embedder=None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        connect(settings.database_url).close()  # bring the schema up to date first
        with ConnectionPool(settings.database_url, configure=register_vector_quietly) as pool:
            app.state.pool = pool
            app.state.settings = settings
            app.state.embedder = embedder or ClipEmbedder(
                settings.clip_model, settings.clip_weights
            )
            yield

    app = FastAPI(title="Rewind", lifespan=lifespan)
    app.include_router(router, prefix="/api")
    if FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True))
    return app


def register_vector_quietly(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.commit()


def get_conn(request: Request) -> Iterator[psycopg.Connection]:
    with request.app.state.pool.connection() as conn:
        yield conn


Conn = Annotated[psycopg.Connection, Depends(get_conn)]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    video_id: int | None = None


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=50)

    @field_validator("name")
    @classmethod
    def tidy(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("give the zone a name")
        return name.strip()

    @field_validator("polygon")
    @classmethod
    def inside_picture(cls, polygon):
        if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in polygon):
            raise ValueError("points must be between 0 and 1")
        return polygon


router = APIRouter()

VIDEO_SQL = """
    SELECT v.id, v.name, v.camera_id, c.name AS camera, v.started_at, v.duration_s, v.status,
           v.ingest_stats, j.progress, j.error, j.attempts
    FROM videos v JOIN cameras c ON c.id = v.camera_id
    LEFT JOIN LATERAL (SELECT * FROM jobs WHERE video_id = v.id ORDER BY id DESC LIMIT 1) j ON true
"""


@router.get("/videos")
def list_videos(conn: Conn):
    return conn.cursor(row_factory=dict_row).execute(VIDEO_SQL + " ORDER BY v.id").fetchall()


@router.get("/videos/{video_id}")
def get_video(video_id: int, conn: Conn):
    row = (
        conn.cursor(row_factory=dict_row)
        .execute(VIDEO_SQL + " WHERE v.id = %s", (video_id,))
        .fetchone()
    )
    if row is None:
        raise HTTPException(404, "No such video")
    return row


@router.post("/videos", status_code=202)
async def upload(
    request: Request, name: str, camera: str = "default", started_at: datetime | None = None
):
    """Store the request body as a video and queue it. Returns before any processing starts.

    The file is the raw body and not a form field, so it goes straight to disk in small pieces. A
    form would be written to a temporary file first and then copied.
    """
    settings: Settings = request.app.state.settings
    name = Path(name.replace("\\", "/")).name
    extension = Path(name).suffix.lower()
    if extension not in EXTENSIONS:
        raise HTTPException(415, f"Use one of: {', '.join(sorted(EXTENSIONS))}")
    folder = settings.data_dir / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{uuid4()}.partial"
    digest, size = hashlib.sha256(), 0
    try:
        with partial.open("wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > settings.max_upload_gb * 1e9:
                    raise HTTPException(413, f"The limit is {settings.max_upload_gb:g} GB")
                digest.update(chunk)
                await run_in_threadpool(file.write, chunk)
        await run_in_threadpool(_check_is_video, partial)
        # Named by content, so the same upload twice is one file, and a user's file name can never
        # choose where we write.
        path = folder / f"{digest.hexdigest()}{extension}"
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)

    def save() -> int:
        with request.app.state.pool.connection() as conn, conn.transaction():
            video_id = register(
                conn,
                path,
                camera=camera.strip() or "default",
                name=name,
                started_at=started_at.astimezone() if started_at else None,
                digest=digest.hexdigest(),
            )
            (status,) = conn.execute(
                "SELECT status FROM videos WHERE id = %s", (video_id,)
            ).fetchone()
            if status != "ready":
                enqueue(conn, video_id)
            return video_id

    return {"id": await run_in_threadpool(save)}


def _check_is_video(path: Path) -> None:
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise HTTPException(422, "That file has no picture in it")
            next(container.decode(video=0))
    except (av.FFmpegError, StopIteration) as error:
        raise HTTPException(422, "That file could not be read as a video") from error


@router.post("/videos/{video_id}/retry", status_code=202)
def retry(video_id: int, conn: Conn):
    get_video(video_id, conn)
    conn.execute("UPDATE videos SET status = 'queued' WHERE id = %s", (video_id,))
    enqueue(conn, video_id)
    return {"id": video_id}


@router.get("/videos/{video_id}/file")
def video_file(video_id: int, request: Request, conn: Conn):
    """The video itself. FileResponse answers range requests, so the browser can jump about."""
    row = conn.execute(
        "SELECT path, playback_path FROM videos WHERE id = %s", (video_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(404, "No such video")
    path = request.app.state.settings.data_dir / row[1] if row[1] else Path(row[0])
    if not path.is_file():
        raise HTTPException(410, "The video file has been moved or deleted")
    return FileResponse(path, media_type="video/mp4")


@router.get("/videos/{video_id}/events")
def video_events(video_id: int, conn: Conn):
    return [_public(m) for m in events(conn, video_id=video_id)]


@router.get("/thumbs/{path:path}")
def thumb(path: str, request: Request):
    root = request.app.state.settings.data_dir.resolve()
    file = (root / path).resolve()
    # Only pictures Rewind made: a path with .. in it must not reach anything else on the disk.
    if not any(file.is_relative_to(root / part) for part in ("thumbs", "events")):
        raise HTTPException(404)
    if not file.is_file():
        raise HTTPException(404)
    return FileResponse(file, media_type="image/jpeg")


@router.post("/ask")
def ask(body: Question, request: Request, conn: Conn):
    """Answer a question. Order questions about one video go to the agent, the rest to search."""
    state = request.app.state
    note = None
    if read_intent(body.question).needs_agent:
        if body.video_id is None:
            note = "Choose one video to ask about what came before or after."
        else:
            get_video(body.video_id, conn)
            try:
                reply = Agent(conn, state.embedder, state.settings).ask(
                    body.question, body.video_id
                )
                return {
                    "mode": "agent",
                    "found": reply.found,
                    "message": reply.text,
                    "moments": [_public(m) for m in reply.moments],
                    "closest": [],
                    "steps": reply.steps,
                    "note": None,
                }
            except AgentUnavailable:
                note = "The agent is not available, so these are plain search results."
    result = answer(conn, state.embedder, body.question, state.settings, body.video_id)
    return {
        "mode": "search",
        "found": result.found,
        "message": result.message,
        "moments": [_public(m) for m in result.moments],
        "closest": [_public(m) for m in result.closest],
        "steps": [],
        "note": note,
    }


@router.get("/cameras/{camera_id}/zones")
def list_zones(camera_id: int, conn: Conn):
    return (
        conn.cursor(row_factory=dict_row)
        .execute(
            "SELECT id, name, polygon FROM zones WHERE camera_id = %s ORDER BY name", (camera_id,)
        )
        .fetchall()
    )


@router.post("/cameras/{camera_id}/zones", status_code=201)
def save_zone(camera_id: int, zone: ZoneIn, conn: Conn):
    """Add a zone, or redraw the one with the same name, and update events for that camera."""
    if not conn.execute("SELECT 1 FROM cameras WHERE id = %s", (camera_id,)).fetchone():
        raise HTTPException(404, "No such camera")
    (zone_id,) = conn.execute(
        "INSERT INTO zones (camera_id, name, polygon) VALUES (%s, %s, %s)"
        " ON CONFLICT (camera_id, name) DO UPDATE SET polygon = excluded.polygon RETURNING id",
        (camera_id, zone.name, Jsonb(zone.polygon)),
    ).fetchone()
    _refresh(conn, camera_id)
    return {"id": zone_id}


@router.delete("/zones/{zone_id}", status_code=204)
def delete_zone(zone_id: int, conn: Conn):
    row = conn.execute("SELECT camera_id FROM zones WHERE id = %s", (zone_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "No such zone")
    # Objects left near this zone keep their event and only lose the link to the zone.
    conn.execute(
        "UPDATE events SET zone_id = NULL WHERE zone_id = %s AND box IS NOT NULL", (zone_id,)
    )
    conn.execute("DELETE FROM zones WHERE id = %s", (zone_id,))
    _refresh(conn, row[0])


def _refresh(conn: psycopg.Connection, camera_id: int) -> None:
    for (video_id,) in conn.execute(
        "SELECT id FROM videos WHERE camera_id = %s AND status = 'ready'", (camera_id,)
    ).fetchall():
        apply_zones(conn, video_id)


def _public(m: Moment) -> dict:
    data = asdict(m)
    data["thumb_url"] = f"/api/thumbs/{Path(m.thumb_path).as_posix()}" if m.thumb_path else None
    del data["thumb_path"]
    return data


app = create_app()
