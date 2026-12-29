"""Make a copy that browsers can play, when the original is in a format they cannot."""

from fractions import Fraction
from pathlib import Path

import av


def browser_can_play(path: Path) -> bool:
    with av.open(str(path)) as container:
        video = container.streams.video[0].codec_context
        return (
            "mp4" in container.format.name
            and video.name == "h264"
            and video.pix_fmt in ("yuv420p", "yuvj420p")
        )


def write_browser_copy(source: Path, target: Path) -> None:
    """Re-encode to H.264 in MP4, keeping each frame's own time. Sound is dropped."""
    partial = target.with_suffix(".partial.mp4")
    # faststart puts the index first, so playback can begin before the whole file has loaded.
    with (
        av.open(str(source)) as inp,
        av.open(str(partial), "w", options={"movflags": "faststart"}) as out,
    ):
        stream_in = inp.streams.video[0]
        stream_out = out.add_stream(
            "libx264", rate=30, options={"crf": "24", "preset": "veryfast", "g": "60"}
        )
        codec = stream_out.codec_context
        # H.264 in this pixel format needs even sizes.
        codec.width = stream_in.codec_context.width // 2 * 2
        codec.height = stream_in.codec_context.height // 2 * 2
        codec.pix_fmt = "yuv420p"
        codec.time_base = Fraction(1, 90000)
        first, last = None, -1
        for frame in inp.decode(stream_in):
            if frame.time is None:
                continue
            first = frame.time if first is None else first
            pts = round((frame.time - first) * 90000)
            if pts <= last:
                continue
            last = pts
            frame = frame.reformat(codec.width, codec.height, "yuv420p")
            frame.pts, frame.time_base = pts, codec.time_base
            frame.pict_type = 0
            out.mux(stream_out.encode(frame))
        out.mux(stream_out.encode())
    partial.replace(target)
