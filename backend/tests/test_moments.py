from rewind.search.frames import Hit, best_moments


def hits(*pairs, video_id=1):
    return [Hit(video_id, "cam", "v.mp4", None, t, "", score) for t, score in pairs]


def times(kept):
    return [h.t for h in kept]


def test_neighbouring_frames_collapse_into_the_best_one():
    ranked = hits((10, 0.9), (11, 0.8), (9, 0.7), (40, 0.6))
    assert times(best_moments(ranked, 5, 5)) == [10, 40]


def test_matches_are_not_chained_across_the_video():
    # Every frame is 3s from the next. Chaining would merge all of them into one moment.
    ranked = hits((0, 0.9), (3, 0.8), (6, 0.7), (9, 0.6), (12, 0.5))
    assert times(best_moments(ranked, 5, 5)) == [0, 6, 12]


def test_same_time_in_two_videos_is_two_moments():
    ranked = hits((10, 0.9)) + hits((10, 0.8), video_id=2)
    assert len(best_moments(ranked, 5, 5)) == 2


def test_stops_at_k():
    assert times(best_moments(hits((0, 0.9), (10, 0.8), (20, 0.7)), 2, 5)) == [0, 10]
