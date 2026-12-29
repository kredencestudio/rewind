import importlib.util

import pytest

from rewind.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("run_eval", REPO_ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


def test_tolerance_is_two_seconds_each_side():
    assert run_eval.is_hit([8.0], [[10, 12]])
    assert run_eval.is_hit([14.0], [[10, 12]])
    assert not run_eval.is_hit([7.9, 14.1], [[10, 12]])


def test_chance_counts_overlapping_ranges_once_and_stops_at_the_video_end():
    # 8-14 and 11-17 cover 8-17, which is 9s of 90s.
    assert run_eval.chance_of_hit([[10, 12], [13, 15]], 90, 1) == pytest.approx(0.1)
    assert run_eval.chance_of_hit([[88, 90]], 90, 1) == pytest.approx(4 / 90)
    assert run_eval.chance_of_hit([[0, 90]], 90, 5) == 1


def test_interval_matches_the_published_wilson_value():
    low, high = run_eval.interval_95(30, 60)
    assert (low, high) == (pytest.approx(0.377, abs=0.001), pytest.approx(0.623, abs=0.001))
