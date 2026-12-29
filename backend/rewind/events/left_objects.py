"""Notice when something is put down and left, or taken away, on a fixed camera.

YOLOv8 finds people reliably but often misses a bag seen from above, and it has no class for most
things people leave behind. So this does not ask "is that a bag?". It asks "is something here that
was not here before, that stayed still, and that a person was next to when it appeared?"
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]

WIDTH = 320  # working width in pixels


@dataclass
class Change:
    kind: str  # "object_left" or "object_removed"
    t_start: float
    t_end: float
    box: Box
    person: int | None


@dataclass
class _Object:
    box: Box
    area: float
    placed_at: float
    person: int | None
    before: np.ndarray  # the whole picture as it was without the object
    reported: bool = False
    look: np.ndarray | None = None  # what is inside the box


@dataclass(frozen=True)
class Person:
    track: int | None
    box: Box


class LeftObjectDetector:
    def __init__(
        self,
        *,
        still_s: float = 5.0,
        alone_s: float = 8.0,
        step: float = 25.0,
        min_area: float = 0.0006,
        max_area: float = 0.05,
    ):
        self.still_s = still_s  # how long something must stay still to be a thing, not a person
        self.alone_s = alone_s  # how long nobody may be near it before it counts as left
        self.step = step  # difference in any colour, 0 to 255, that counts as new
        self.min_area = min_area  # share of the picture
        self.max_area = max_area
        self._background: np.ndarray | None = None
        self._people: deque[tuple[float, list[Person]]] = deque()
        self._first_seen: dict[int, float] = {}  # by track
        self._objects: list[_Object] = []

    def update(self, t: float, picture: np.ndarray, people: list[Person]) -> list[Change]:
        """Take the next frame, as float32 BGR, and the people in it. Returns what it settled."""
        self._people.append((t, people))
        while self._people[0][0] < t - 120:
            self._people.popleft()
        for p in people:
            if p.track is not None:
                self._first_seen.setdefault(p.track, t)
        # Behind a person we cannot see, so those pixels keep whatever was known about them.
        visible = ~self._mask([p.box for p in people], picture.shape[:2], grow=0.1)

        if self._background is None:
            self._restart(t, picture, visible)
            return []
        dt, self._t = t - self._t, t

        # The first clear view of a spot that had someone in front of it is its background.
        first_view = visible & ~self._seen
        self._background[first_view] = picture[first_view]
        self._seen |= visible

        new = _difference(picture, self._background) > self.step
        steady = _difference(picture, self._previous) < self.step / 2
        self._previous = picture
        if (new & visible).sum() > 0.35 * visible.sum():
            # Lights switched, or the camera changed exposure. Nothing can be compared with before.
            self._restart(t, picture, visible)
            return []

        waiting = visible & new & steady
        self._since[waiting & (self._still == 0)] = t
        self._still[waiting] += dt
        self._still[visible & new & ~steady] = 0
        self._still[visible & ~new] = 0
        # Follow slow changes of daylight where nothing is happening.
        calm = visible & ~new
        self._background[calm] += 0.02 * (picture[calm] - self._background[calm])

        return self._settle(t, picture) + self._check_left(t, picture, people)

    def _restart(self, t: float, picture: np.ndarray, visible: np.ndarray) -> None:
        self._t = t
        self._background = picture.copy()
        self._seen = visible
        self._previous = picture
        self._still = np.zeros(picture.shape[:2], np.float32)
        self._since = np.zeros(picture.shape[:2], np.float64)
        for o in self._objects:
            # Its old surroundings no longer look the same, so its removal cannot be recognised by
            # comparing with them. The outline check in _settle still can.
            o.before = None
            o.look = None

    def _settle(self, t: float, picture: np.ndarray) -> list[Change]:
        """Deal with each patch that is new and has now been still for long enough."""
        ready = self._still >= self.still_s
        if not ready.any():
            return []
        # Take in the slower parts of the same object, so it is picked up whole.
        nearly = self._still >= self.still_s * 0.5
        joined = cv2.morphologyEx(
            nearly.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
        height, width = ready.shape
        changes = []
        for i in range(1, count):
            patch = labels == i
            if not (patch & ready).any():
                continue
            x, y, w, h, _ = stats[i]
            box = tuple(
                float(v) for v in (x / width, y / height, (x + w) / width, (y + h) / height)
            )
            solid = patch & nearly
            area = float(solid.mean())
            since = float(np.median(self._since[solid]))
            known = next((o for o in self._objects if _gap(o.box, box) == 0), None)

            if known is not None and area >= 0.4 * known.area and self._gone(known, picture, patch):
                self._objects.remove(known)
                if known.reported:
                    person = self._person_near(box, since - 5, since + 1)
                    track = person.track if person else None
                    changes.append(Change("object_removed", since, since, known.box, track))
            elif known is not None:
                # More of it came into view, or it was nudged or fell over.
                known.box = _around(known.box, box)
                known.area = max(known.area, area)
                known.look = None
            elif (
                self.min_area <= area <= self.max_area
                and _whole(box)
                and self._sharp(picture, patch)
            ):
                person = self._person_near(box, since - 5, since + 1)
                if person is not None:
                    self._objects.append(
                        _Object(box, area, since, person.track, self._background.copy())
                    )
            # Either way it is part of the scene from now on.
            region = cv2.dilate(patch.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            self._background[region] = picture[region]
            self._still[region] = 0
        return changes

    def _gone(self, known: _Object, picture: np.ndarray, patch: np.ndarray) -> bool:
        """Whether the spot now looks as it did before the object came."""
        if known.before is not None:
            return float(_difference(picture, known.before)[patch].mean()) < self.step
        return not self._sharp(picture, patch)

    def _sharp(self, picture: np.ndarray, patch: np.ndarray) -> bool:
        """Whether the patch has an outline now. A shadow, or a spot just vacated, has less."""
        return _outline(picture, patch) > 0.6 * _outline(self._background, patch)

    def _check_left(self, t: float, picture: np.ndarray, people: list[Person]) -> list[Change]:
        """Report objects whose owner has been away for long enough."""
        changes = []
        for o in list(self._objects):
            if o.reported:
                continue
            if not any(_gap(p.box, o.box) == 0 for p in people):
                look = _crop(picture, o.box)
                if o.look is None or o.look.shape != look.shape:
                    o.look = look.copy()
                elif float(_difference(look, o.look).mean()) > self.step / 2:
                    # It moved, so it was no object. A person the detector missed can sit still for
                    # a while, but not for long. Put the old background back, so that anything
                    # that really is there shows up again.
                    self._objects.remove(o)
                    if o.before is not None:
                        _crop(self._background, o.box)[:] = _crop(o.before, o.box)
                        _crop(self._still, o.box)[:] = 0
                    continue
            last_near = self._owner_last_near(o)
            if t - last_near >= self.alone_s:
                o.reported = True
                changes.append(Change("object_left", o.placed_at, last_near, o.box, o.person))
        return changes

    def _owner_last_near(self, o: _Object) -> float:
        """When the owner, or anyone who was there with them, was last beside the object.

        Someone who only turned up later is walking past. They must not reset the clock, or a bag
        in a busy corridor would never count as left.
        """
        for t, people in reversed(self._people):
            if t <= o.placed_at:
                break
            for p in people:
                newcomer = p.track is not None and self._first_seen[p.track] > o.placed_at
                if not newcomer and _near(p.box, o.box):
                    return t
        return o.placed_at

    def _person_near(self, box: Box, start: float, end: float) -> Person | None:
        """The person closest to the box in that time, if anyone was close enough."""
        found = [
            (_gap(p.box, box), p)
            for t, people in self._people
            if start <= t <= end
            for p in people
            if _near(p.box, box)
        ]
        # Prefer someone being tracked, so the event can name them.
        return min(found, key=lambda f: (f[1].track is None, f[0]))[1] if found else None

    @staticmethod
    def _mask(boxes: list[Box], shape: tuple[int, int], grow: float) -> np.ndarray:
        height, width = shape
        mask = np.zeros(shape, bool)
        for x1, y1, x2, y2 in boxes:
            dx, dy = (x2 - x1) * grow, (y2 - y1) * grow
            mask[
                max(0, int((y1 - dy) * height)) : int((y2 + dy) * height) + 1,
                max(0, int((x1 - dx) * width)) : int((x2 + dx) * width) + 1,
            ] = True
        return mask


def _gap(a: Box, b: Box) -> float:
    """Distance between two boxes, 0 when they touch."""
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return (dx * dx + dy * dy) ** 0.5


def _difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pixel, the largest difference in blue, green or red.

    Grey alone would miss a purple bag in front of a curtain of the same brightness.
    """
    return np.abs(a - b).max(axis=2)


def _outline(picture: np.ndarray, patch: np.ndarray) -> float:
    """How strong the edges are along the border of a patch."""
    grey = picture.mean(axis=2)
    ring = cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    dx, dy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    return float(cv2.magnitude(dx, dy)[ring > 0].mean())


def _crop(picture: np.ndarray, box: Box) -> np.ndarray:
    height, width = picture.shape[:2]
    return picture[
        int(box[1] * height) : int(box[3] * height) + 1,
        int(box[0] * width) : int(box[2] * width) + 1,
    ]


def _around(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _whole(box: Box) -> bool:
    """False when cut off by the picture's edge, where it is usually part of someone leaving."""
    return box[0] > 0.01 and box[1] > 0.01 and box[2] < 0.99 and box[3] < 0.99


def _near(person: Box, thing: Box) -> bool:
    """Within half the person's own height, which adjusts for how far away they are."""
    return _gap(person, thing) < 0.5 * (person[3] - person[1])
