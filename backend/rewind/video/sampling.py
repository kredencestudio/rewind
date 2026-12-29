"""Choose which decoded frames to keep."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample[F]:
    """A kept frame and the time range it stands for."""

    t_start: float
    t_end: float
    frame: F


def sample_fixed_rate[F](frames: Iterable[tuple[float, F]], fps: float) -> Iterator[Sample[F]]:
    """Keep the first frame at or after each tick of a 1/fps clock.

    Ticks sit on a fixed grid, so small timestamp errors do not add up. Each sample's range ends
    where the next begins, so every second of the video belongs to exactly one sample.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    kept: tuple[float, F] | None = None
    tick = 0
    last_t = 0.0
    for t, frame in frames:
        last_t = t
        # The tolerance absorbs timestamps such as 0.99999 that mean 1.0.
        if t * fps + 1e-3 < tick:
            continue
        if kept is not None:
            yield Sample(kept[0], t, kept[1])
        kept = (t, frame)
        # Skip ticks that fell inside a gap in the recording.
        tick = int(t * fps + 1e-3) + 1
    if kept is not None:
        yield Sample(kept[0], max(last_t, kept[0]), kept[1])
