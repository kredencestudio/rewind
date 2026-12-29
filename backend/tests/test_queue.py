from uuid import uuid4

import pytest
from helpers import ColourEmbedder, ScriptedTracker, write_video

from rewind.config import Settings
from rewind.db.connection import connect
from rewind.pipeline import register
from rewind.worker.main import run_one
from rewind.worker.queue import claim, enqueue, finish, renew


@pytest.fixture
def video_id(conn, tmp_path):
    path = tmp_path / "v.mp4"
    write_video(path, [(5, 10, (200, 0, 0))])
    video_id = register(conn, path, camera="door", status="queued")
    enqueue(conn, video_id)
    conn.commit()
    return video_id


def lapse(conn):
    conn.execute("UPDATE jobs SET lease_until = now() - interval '1 second'")
    conn.commit()


def jobs(conn):
    return conn.execute("SELECT status, attempts FROM jobs ORDER BY id").fetchall()


def test_two_workers_never_get_the_same_job(conn, video_id):
    with connect(conn.info.dsn + " password=" + conn.info.password) as other:
        # The first worker has claimed the row but not committed yet. The second must not wait.
        with conn.transaction():
            assert claim(conn, uuid4())
            other.execute("SET lock_timeout = '1s'")
            other.commit()
            assert claim(other, uuid4()) is None


def test_queueing_a_waiting_video_again_adds_nothing(conn, video_id):
    enqueue(conn, video_id)
    assert jobs(conn) == [("queued", 0)]


def test_a_crashed_workers_job_is_taken_over_and_the_old_worker_is_shut_out(conn, video_id):
    crashed, fresh = uuid4(), uuid4()
    job, _ = claim(conn, crashed)
    assert claim(conn, fresh) is None
    lapse(conn)
    assert claim(conn, fresh) == (job, video_id)
    assert not renew(conn, job, crashed, 0.5)
    finish(conn, job, crashed)
    assert jobs(conn) == [("running", 2)]


def test_a_job_that_kills_every_worker_is_given_up(conn, video_id):
    for _ in range(3):
        assert claim(conn, uuid4())
        lapse(conn)
    assert claim(conn, uuid4()) is None
    assert jobs(conn) == [("failed", 3)]
    assert conn.execute("SELECT status FROM videos").fetchone() == ("failed",)


def settings_for(conn, tmp_path):
    url = f"postgresql://{conn.info.user}:{conn.info.password}@{conn.info.host}:{conn.info.port}"
    return Settings(data_dir=tmp_path, database_url=f"{url}/{conn.info.dbname}")


def test_worker_processes_a_video_and_reports_a_broken_one(conn, video_id, tmp_path):
    settings = settings_for(conn, tmp_path)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    enqueue(conn, register(conn, broken, camera="door", status="queued"))
    conn.commit()
    worker, tools = uuid4(), (ColourEmbedder(), ScriptedTracker())
    assert run_one(conn, settings, worker, *tools)
    assert run_one(conn, settings, worker, *tools)
    assert not run_one(conn, settings, worker, *tools)
    assert [s for s, _ in jobs(conn)] == ["done", "failed"]
    statuses = conn.execute("SELECT status FROM videos ORDER BY id").fetchall()
    assert statuses == [("ready",), ("failed",)]
