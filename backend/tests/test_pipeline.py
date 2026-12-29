"""Ingest and search against a real database and real video files, with a stand-in for CLIP."""

import pytest
from helpers import ColourEmbedder, ScriptedTracker, write_video

from rewind.config import Settings
from rewind.pipeline import process, register
from rewind.search.frames import ranked_frames, search


@pytest.fixture
def video(tmp_path):
    # 10s of green at 30 fps, then 10s of red at 5 fps, then 10s of green at 30 fps.
    path = tmp_path / "v.mp4"
    write_video(path, [(10, 30, (0, 200, 0)), (10, 5, (200, 0, 0)), (10, 30, (0, 200, 0))])
    return path


def run(conn, path, tmp_path, embedder=None, tracker=None, **settings):
    settings = Settings(data_dir=tmp_path, **({"skip_unchanged": False} | settings))
    video_id = register(conn, path, camera="door")
    conn.commit()
    return video_id, process(conn, video_id, embedder or ColourEmbedder(), tracker, settings)


def count(conn):
    return conn.execute("SELECT count(*) FROM frames").fetchone()[0]


def test_finds_the_right_time_when_the_frame_rate_varies(conn, video, tmp_path):
    video_id, stats = run(conn, video, tmp_path)
    assert stats.frames == 30
    red = ColourEmbedder().embed_text("red")
    # Counting frames at a fixed 30 fps would put red at 10s to 11.7s.
    ranked = ranked_frames(conn, red, "colour", 10, video_id)
    assert sorted(round(h.t) for h in ranked) == list(range(10, 20))
    best = search(conn, red, "colour", k=1, gap_s=5)[0]
    assert 10 <= best.t < 20
    assert (tmp_path / best.thumb_path).is_file()


def test_ingesting_twice_replaces_frames(conn, video, tmp_path):
    first, _ = run(conn, video, tmp_path)
    second, _ = run(conn, video, tmp_path)
    assert first == second
    assert count(conn) == 30


def test_a_crash_keeps_the_previous_frames(conn, video, tmp_path):
    run(conn, video, tmp_path)

    class Broken(ColourEmbedder):
        calls = 0

        def embed_images(self, images):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("out of memory")
            return super().embed_images(images)

    with pytest.raises(RuntimeError):
        run(conn, video, tmp_path, Broken())
    assert count(conn) == 30
    assert conn.execute("SELECT status FROM videos").fetchone() == ("failed",)


def test_other_models_vectors_are_never_searched(conn, video, tmp_path):
    run(conn, video, tmp_path)
    red = ColourEmbedder().embed_text("red")
    assert search(conn, red, "another-model", k=5, gap_s=5) == []


def test_search_looks_past_a_long_scene_that_fills_the_first_page(conn, tmp_path):
    # 230 identical red frames outrank 5 green ones, and page one holds only 200.
    path = tmp_path / "long.mp4"
    write_video(path, [(230, 2, (200, 0, 0)), (5, 2, (0, 200, 0))])
    run(conn, path, tmp_path)
    red = ColourEmbedder().embed_text("red")
    moments = search(conn, red, "colour", k=2, gap_s=228)
    assert len(moments) == 2


def test_unchanged_frames_are_skipped_but_their_time_is_still_covered(conn, video, tmp_path):
    video_id, stats = run(conn, video, tmp_path, skip_unchanged=True, max_gap_s=8)
    assert stats.sampled == 30
    assert stats.frames == 6  # each 10s scene: its first frame, and one more after 8s
    spans = conn.execute(
        "SELECT t_start, t_end FROM frames WHERE video_id = %s ORDER BY t_start", (video_id,)
    ).fetchall()
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(spans, spans[1:], strict=False))
    assert spans[-1][1] == pytest.approx(30, abs=1)


def test_people_become_events_and_zones_can_be_added_later(conn, video, tmp_path):
    from psycopg.types.json import Jsonb

    from rewind.events.analyse import apply_zones
    from rewind.search.moments import events

    # Walks from the left edge to the right one between 2s and 12s, at 5 frames a second.
    def script(n):
        t = n / 5
        x = (t - 2) / 10 * 0.8
        return [(7, "person", (x, 0.4, x + 0.2, 0.9))] if 2 <= t <= 12 else []

    # Every frame must reach the tracker, so make sure something always moves.
    moving = tmp_path / "moving.mp4"
    write_video(moving, [(1, 5, (n * 90 % 256, 0, 0)) for n in range(20)])
    video_id, _ = run(conn, moving, tmp_path, tracker=ScriptedTracker(script))
    assert [e.event_type for e in events(conn, video_id=video_id)] == [
        "person_appeared",
        "person_gone",
    ]

    (camera,) = conn.execute("SELECT camera_id FROM videos").fetchone()
    door = [[0.6, 0.5], [1, 0.5], [1, 1], [0.6, 1]]
    conn.execute(
        "INSERT INTO zones (camera_id, name, polygon) VALUES (%s, 'door', %s)",
        (camera, Jsonb(door)),
    )
    for _ in range(2):  # doing it again must not add a second copy
        apply_zones(conn, video_id)
    (entered,) = events(conn, video_id=video_id, types=["zone_entered"])
    assert entered.text == 'Person 1 entered "door"'
    assert entered.t == pytest.approx(8.25, abs=0.5)  # the feet reach x = 0.6
