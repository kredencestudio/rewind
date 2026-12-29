"""Stand-ins for the models, and small made-up videos."""

from fractions import Fraction

import av
import numpy as np

from rewind.vision.tracker import Detection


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


class ScriptedTracker:
    """Returns what a function says is in each frame, in place of YOLO."""

    def __init__(self, script=lambda n: []):
        self.script = script

    def reset(self):
        self.n = -1

    def update(self, image):
        self.n += 1
        return [Detection(track, label, 0.9, box) for track, label, box in self.script(self.n)]
