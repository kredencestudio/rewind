"""Ingest and search against a real database and real video files, with a stand-in for CLIP."""

from fractions import Fraction

import av
import numpy as np
import pytest

from rewind.pipeline import ingest
from rewind.search.frames import ranked_frames, search


class ColourEmbedder:
    """Describes an image by its average colour, so the right answer is known."""

    name = "colour"
    device = "cpu"
    batch_size = 4

    def embed_images(self, images):
        return np.stack([self._vector(np.asarray(i).mean(axis=(0, 1))) for i in images])

    def embed_text(self, text):
        return self._vector({"red": (255, 0, 0), "blue": (0, 0, 255)}[text])

    def _vector(self, rgb):
        vector = np.zeros(512, dtype=np.float32)
        vector[:3] = np.asarray(rgb) + 1
        return vector / np.linalg.norm(vector)


def write_video(path, scenes):
    """scenes: (seconds, frames per second, colour). Rates may differ, as on real recorders."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 64, "yuv420p"
        codec.time_base = Fraction(1, 1000)
        start = 0.0
        for seconds, fps, colour in scenes:
            for i in range(int(seconds * fps)):
                pixels = np.full((64, 64, 3), colour, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = round((start + i / fps) * 1000)
                frame.time_base = Fraction(1, 1000)
                out.mux(stream.encode(frame))
            start += seconds
        out.mux(stream.encode())


@pytest.fixture
def video(tmp_path):
    # 10s of green at 30 fps, then 10s of red at 5 fps, then 10s of green at 30 fps.
    path = tmp_path / "v.mp4"
    write_video(path, [(10, 30, (0, 200, 0)), (10, 5, (200, 0, 0)), (10, 30, (0, 200, 0))])
    return path


def run(conn, path, tmp_path, embedder=None):
    return ingest(
        conn, embedder or ColourEmbedder(), path, camera="door", data_dir=tmp_path, fps=1.0
    )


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
