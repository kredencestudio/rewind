"""Turn raw tracks into people who appear, leave and enter zones."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from rewind.vision.tracker import PERSON, Detection

Box = tuple[float, float, float, float]


@dataclass
class Track:
    number: int
    label: str
    points: list[tuple[float, Box, float]] = field(default_factory=list)  # time, box, confidence

    @property
    def first_seen(self) -> float:
        return self.points[0][0]

    @property
    def last_seen(self) -> float:
        return self.points[-1][0]


class TrackBook:
    """Collects detections into tracks, and rejoins a track that ByteTrack broke in two."""

    def __init__(self, rejoin_s: float = 3.0, min_length_s: float = 1.0):
        self.rejoin_s = rejoin_s
        self.min_length_s = min_length_s
        self._tracks: dict[int, Track] = {}  # by ByteTrack's id
        self._all: list[Track] = []

    def add(self, t: float, detections: list[Detection]) -> dict[int, int]:
        """Returns this frame's ByteTrack ids mapped to our track numbers."""
        present = {d.track for d in detections}
        for d in detections:
            if d.track is None:
                continue
            track = self._tracks.get(d.track)
            # ByteTrack can bring back an old id after we rejoined its track to a newer one. One
            # person cannot be in two places, so the second id in a frame starts its own track.
            if track is None or (track.points and track.last_seen == t):
                track = self._lost_nearby(t, d, present) or self._new(d.label)
                self._tracks[d.track] = track
            track.points.append((t, d.box, d.confidence))
        return {d.track: self._tracks[d.track].number for d in detections if d.track is not None}

    def finished(self) -> list[Track]:
        """Tracks long enough to be real. Very short ones are usually shadows or reflections."""
        return [t for t in self._all if t.last_seen - t.first_seen >= self.min_length_s]

    def _new(self, label: str) -> Track:
        track = Track(len(self._all) + 1, label)
        self._all.append(track)
        return track

    def _lost_nearby(self, t: float, d: Detection, present: set[int | None]) -> Track | None:
        in_use = {id(track) for key, track in self._tracks.items() if key in present}
        best, best_distance = None, 1.0
        for track in self._all:
            if id(track) in in_use or track.label != d.label or t - track.last_seen > self.rejoin_s:
                continue
            _, box, _ = track.points[-1]
            distance = np.hypot(*(np.subtract(_centre(box), _centre(d.box))))
            # Allow one body height of movement while they were out of sight.
            limit = max(box[3] - box[1], d.box[3] - d.box[1])
            if distance < min(limit, best_distance):
                best, best_distance = track, distance
        return best


def people(tracks: list[Track]) -> list[Track]:
    return [t for t in tracks if t.label == PERSON]


def zone_entries(track: Track, polygon: list[list[float]], stay_s: float = 1.0) -> list[float]:
    """Times when a person walks into a zone and stays at least stay_s.

    Uses the point where the feet are. The middle of the body can be "in" a doorway that the person
    is only walking past in front of.
    """
    shape = np.array(polygon, dtype=np.float32)
    entries, entered, reported = [], None, False
    for t, (x1, _, x2, y2), _ in track.points:
        inside = cv2.pointPolygonTest(shape, ((x1 + x2) / 2, y2), False) >= 0
        if not inside:
            entered, reported = None, False
        elif entered is None:
            # Someone already inside when the recording starts did not enter it.
            entered, reported = t, t <= 1
        elif not reported and t - entered >= stay_s:
            entries.append(entered)
            reported = True
    return entries


def near_zone(box: Box, polygon: list[list[float]], reach: float = 0.1) -> bool:
    """Whether a box is inside a zone or within a tenth of the picture of it."""
    shape = np.array(polygon, dtype=np.float32)
    point = ((box[0] + box[2]) / 2, box[3])
    return cv2.pointPolygonTest(shape, point, True) >= -reach


def _centre(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
