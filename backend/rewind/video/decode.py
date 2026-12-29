"""Read frames from a video file with their real timestamps."""

from collections.abc import Iterator
from pathlib import Path

import av


def iter_frames(path: Path) -> Iterator[tuple[float, av.VideoFrame]]:
    """Yield (seconds from the start of the video, frame) in display order.

    The time comes from the timestamp stored with each frame. Frame number / fps would drift on
    recordings whose frame rate varies. Frames stay undecoded to RGB, because most get dropped.
    """
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        first = None
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            if first is None:
                first = frame.time
            yield frame.time - first, frame
