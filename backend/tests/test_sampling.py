import pytest

from rewind.video.sampling import sample_fixed_rate


def starts(times, fps=1.0):
    return [s.t_start for s in sample_fixed_rate([(t, None) for t in times], fps)]


def test_keeps_one_frame_per_second_at_25_fps():
    assert starts([i / 25 for i in range(100)]) == [0, 1, 2, 3]


def test_does_not_drift_when_frames_never_land_on_the_tick():
    # 0.7s apart. "One second after the last kept frame" would give 0, 1.4, 2.8, 4.2...
    assert starts([i * 0.7 for i in range(9)]) == pytest.approx([0, 1.4, 2.1, 3.5, 4.2, 5.6])


def test_a_gap_in_the_recording_is_not_followed_by_a_burst():
    assert starts([0, 0.5, 10.2, 10.4, 10.6, 11.0]) == [0, 10.2, 11.0]


def test_ranges_cover_the_video_without_overlap():
    samples = list(sample_fixed_rate([(i / 10, None) for i in range(35)], 1.0))
    assert [(s.t_start, s.t_end) for s in samples] == [(0, 1), (1, 2), (2, 3), (3, 3.4)]


def test_empty_video_and_bad_rate():
    assert starts([]) == []
    with pytest.raises(ValueError):
        starts([0], fps=0)
