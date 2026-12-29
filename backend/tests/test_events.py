"""The left-object detector and track rules, on a made-up scene where the truth is known."""

import numpy as np

from rewind.events.left_objects import LeftObjectDetector, Person
from rewind.events.tracks import TrackBook, zone_entries
from rewind.vision.tracker import Detection

BAG = (150, 120, 170, 136)  # left, top, right, bottom in a 320 x 180 picture


def scene(person_x=None, bag=False):
    rows, cols = np.mgrid[0:180, 0:320]
    picture = np.repeat((100 + 30 * np.sin(cols / 9) * np.cos(rows / 7))[..., None], 3, axis=2)
    if bag:
        x1, y1, x2, y2 = BAG
        picture[y1:y2, x1:x2] = (30, 40, 200)
    people = []
    if person_x is not None and -20 < person_x < 320:
        left, right = max(0, person_x), min(320, person_x + 20)
        if right > left:
            picture[70:140, left:right] = (220, 220, 210)
            people = [Person(1, (left / 320, 70 / 180, right / 320, 140 / 180))]
    return picture.astype(np.float32), people


def watch(seconds, look):
    detector, found = LeftObjectDetector(), []
    for n in range(seconds * 5):
        picture, people = scene(*look(n / 5))
        found += detector.update(n / 5, picture, people)
    return found


def walk(t, start):
    """Crosses the picture in 16 seconds."""
    return int((t - start) * 20) if start <= t <= start + 16 else None


def test_a_bag_put_down_and_walked_away_from_is_reported_once():
    # The person reaches the bag's place 13s in. The bag stays when they go on.
    found = watch(60, lambda t: (walk(t, 5), t > 13))
    (left,) = [c for c in found if c.kind == "object_left"]
    assert 11 <= left.t_start <= 16
    assert left.person == 1
    centre = (left.box[0] + left.box[2]) / 2 * 320
    assert 145 < centre < 175


def test_walking_past_leaves_nothing():
    assert watch(60, lambda t: (walk(t, 5), False)) == []


def test_something_that_was_always_there_is_not_left():
    assert watch(60, lambda t: (walk(t, 5), True)) == []


def person(track, x=0.5):
    return Detection(track, "person", 0.9, (x, 0.3, x + 0.1, 0.8))


def test_a_track_broken_by_an_obstacle_is_rejoined():
    book = TrackBook()
    for t in (0, 1, 2):
        book.add(t, [person(1)])
    for t in (4, 5, 6):
        book.add(t, [person(2)])
    (track,) = book.finished()
    assert (track.first_seen, track.last_seen) == (0, 6)


def test_a_track_is_never_in_two_places_at_once():
    # Track 1 is lost and rejoined as 2. Then ByteTrack brings 1 back beside 2.
    book = TrackBook()
    book.add(0, [person(1)])
    book.add(1, [person(2)])
    book.add(2, [person(2), person(1, 0.52)])
    for track in book.finished():
        times = [t for t, _, _ in track.points]
        assert len(times) == len(set(times))


def test_brushing_past_a_zone_does_not_count_as_entering():
    door = [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]
    book = TrackBook()
    for n, x in enumerate(
        [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.1, 0.2, 0.5, 0.3, 0.2, 0.6, 0.7, 0.7, 0.7, 0.7, 0.7]
    ):
        book.add(n / 4, [person(1, x)])
    assert zone_entries(book.finished()[0], door) == [11 / 4]
