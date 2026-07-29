from selective_hearing.activity import is_speaking
from selective_hearing.domain import TimeRange


def test_empty_activity_is_quiet() -> None:
    assert is_speaking((), 1.0) is False


def test_activity_uses_inclusive_start_and_exclusive_end() -> None:
    activity = (TimeRange(1.0, 2.0), TimeRange(3.0, 4.0))

    assert is_speaking(activity, 1.0) is True
    assert is_speaking(activity, 1.999) is True
    assert is_speaking(activity, 2.0) is False
    assert is_speaking(activity, 2.5) is False
    assert is_speaking(activity, 3.0) is True
    assert is_speaking(activity, 4.0) is False


def test_negative_playback_position_is_quiet() -> None:
    assert is_speaking((TimeRange(0.0, 1.0),), -0.1) is False


def test_overlapping_people_are_evaluated_independently() -> None:
    first = (TimeRange(1.0, 3.0),)
    second = (TimeRange(2.0, 4.0),)

    assert is_speaking(first, 2.5) is True
    assert is_speaking(second, 2.5) is True
