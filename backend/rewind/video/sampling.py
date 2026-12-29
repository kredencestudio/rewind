"""Choose which decoded frames to keep."""

from collections.abc import Callable, Iterable, Iterator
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


def drop_unchanged[F, V](
    samples: Iterable[Sample[F]],
    look: Callable[[F], V],
    change: Callable[[V, V], float],
    threshold: float,
    max_gap_s: float,
) -> Iterator[Sample[F]]:
    """Keep a sample only when it differs from the last one kept.

    Comparing with the last kept sample, not the previous one, means slow change adds up until it
    is noticed. A kept sample's range stretches over the ones dropped after it, so every second of
    video still leads to a searchable frame.
    """
    kept: Sample[F] | None = None
    kept_view: V | None = None
    for sample in samples:
        view = look(sample.frame)
        if kept is not None:
            same = change(kept_view, view) <= threshold
            if same and sample.t_start - kept.t_start < max_gap_s:
                kept = Sample(kept.t_start, sample.t_end, kept.frame)
                continue
            yield kept
        kept, kept_view = sample, view
    if kept is not None:
        yield kept
