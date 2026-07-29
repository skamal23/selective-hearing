from selective_hearing.domain import FaceBox
from selective_hearing.tracking import BoxTracker


def test_tracker_keeps_identity_when_detection_order_changes() -> None:
    tracker = BoxTracker(max_missing_frames=2)

    first = tracker.update(
        [FaceBox(0.10, 0.20, 0.20, 0.30), FaceBox(0.70, 0.20, 0.20, 0.30)]
    )
    second = tracker.update(
        [FaceBox(0.69, 0.20, 0.20, 0.30), FaceBox(0.11, 0.20, 0.20, 0.30)]
    )

    assert first == [("speaker-1", first[0][1]), ("speaker-2", first[1][1])]
    assert [speaker_id for speaker_id, _ in second] == ["speaker-2", "speaker-1"]


def test_tracker_recovers_identity_after_short_missed_detection() -> None:
    tracker = BoxTracker(max_missing_frames=2)
    tracker.update([FaceBox(0.10, 0.20, 0.20, 0.30)])
    tracker.update([])

    recovered = tracker.update([FaceBox(0.12, 0.20, 0.20, 0.30)])

    assert recovered[0][0] == "speaker-1"


def test_tracker_creates_new_identity_after_track_expires() -> None:
    tracker = BoxTracker(max_missing_frames=1)
    tracker.update([FaceBox(0.10, 0.20, 0.20, 0.30)])
    tracker.update([])
    tracker.update([])

    replacement = tracker.update([FaceBox(0.10, 0.20, 0.20, 0.30)])

    assert replacement[0][0] == "speaker-2"
