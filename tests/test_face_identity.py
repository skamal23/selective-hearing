from pathlib import Path

import cv2
import numpy as np
import pytest

import selective_hearing.face_identity as face_identity_module
from selective_hearing.domain import FaceBox, FaceObservation, FaceTracklet
from selective_hearing.face_identity import (
    AdaptiveFaceScanner,
    FaceCandidate,
    FaceDetection,
    TrackletBuilder,
    merge_tracklets,
    propagate_face_detection,
    proxy_dimensions,
    scale_yunet_detection,
)


def test_scale_yunet_detection_scales_box_and_all_five_landmarks() -> None:
    raw = np.arange(15, dtype=np.float32)

    scaled = scale_yunet_detection(raw, scale_x=2.0, scale_y=3.0)

    x_fields = (0, 2, 4, 6, 8, 10, 12)
    y_fields = (1, 3, 5, 7, 9, 11, 13)
    assert scaled[list(x_fields)].tolist() == (raw[list(x_fields)] * 2).tolist()
    assert scaled[list(y_fields)].tolist() == (raw[list(y_fields)] * 3).tolist()
    assert scaled[14] == raw[14]


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (3840, 2160, (960, 540)),
        (1080, 1920, (540, 960)),
        (640, 360, (640, 360)),
        (641, 359, (640, 358)),
    ],
)
def test_proxy_dimensions_cap_long_edge_without_upscaling(
    width: int,
    height: int,
    expected,
) -> None:
    assert proxy_dimensions(width, height) == expected


def test_propagate_face_detection_tracks_landmark_translation() -> None:
    previous = np.zeros((120, 160), dtype=np.uint8)
    detection = _candidate(0.25, (1.0, 0.0)).detection
    for x, y in detection.landmarks:
        cv2.circle(previous, (round(x * 160), round(y * 120)), 5, 255, -1)
        cv2.line(
            previous,
            (round(x * 160) - 4, round(y * 120)),
            (round(x * 160) + 4, round(y * 120)),
            80,
            1,
        )
    transform = np.float32([[1, 0, 3], [0, 1, 2]])
    current = cv2.warpAffine(previous, transform, (160, 120))

    propagated = propagate_face_detection(previous, current, detection)

    assert propagated is not None
    assert propagated.box.x == pytest.approx(detection.box.x + 3 / 160, abs=0.01)
    assert propagated.box.y == pytest.approx(detection.box.y + 2 / 120, abs=0.01)


def test_propagate_face_detection_rejects_lost_landmarks() -> None:
    previous = np.zeros((120, 160), dtype=np.uint8)
    detection = _candidate(0.25, (1.0, 0.0)).detection
    for x, y in detection.landmarks:
        cv2.circle(previous, (round(x * 160), round(y * 120)), 4, 255, -1)

    assert propagate_face_detection(previous, np.zeros_like(previous), detection) is None


def test_adaptive_face_scanner_detects_keyframes_and_tracks_between_them() -> None:
    detection = _candidate(0.25, (1.0, 0.0)).detection

    class Detector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            return (detection,)

    detector = Detector()
    scanner = AdaptiveFaceScanner(
        detector,
        detection_interval=3,
        propagator=lambda previous, current, item: item,
    )
    frame = _frame()

    results = [scanner.scan(index, 0, frame) for index in range(4)]

    assert detector.calls == 2
    assert all(result == (detection,) for result in results)
    assert scanner.last_was_detection is True


def test_adaptive_face_scanner_can_refresh_tracked_box_before_identity_embedding() -> None:
    detection = _candidate(0.25, (1.0, 0.0)).detection

    class Detector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            return (detection,)

    detector = Detector()
    scanner = AdaptiveFaceScanner(
        detector,
        detection_interval=5,
        propagator=lambda previous, current, item: item,
    )
    frame = _frame()

    scanner.scan(0, 0, frame)
    scanner.scan(1, 0, frame)
    assert scanner.last_was_detection is False

    refreshed = scanner.redetect(frame)

    assert refreshed == (detection,)
    assert scanner.last_was_detection is True
    assert detector.calls == 2


def test_adaptive_face_scanner_redetects_after_flow_failure_and_scene_cut() -> None:
    detection = _candidate(0.25, (1.0, 0.0)).detection

    class Detector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            return (detection,)

    detector = Detector()
    scanner = AdaptiveFaceScanner(
        detector,
        detection_interval=5,
        propagator=lambda previous, current, item: None,
    )
    frame = _frame()

    scanner.scan(0, 0, frame)
    scanner.scan(1, 0, frame)
    scanner.scan(2, 1, frame)

    assert detector.calls == 3


def test_tracklet_builder_keeps_embedding_identity_through_crossing(tmp_path: Path) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    embedding_a = (1.0, 0.0, 0.0)
    embedding_b = (0.0, 1.0, 0.0)

    builder.update(0, 0, frame, [_candidate(0.1, embedding_a), _candidate(0.7, embedding_b)])
    builder.update(1, 0, frame, [_candidate(0.4, embedding_b), _candidate(0.4, embedding_a)])
    builder.update(2, 0, frame, [_candidate(0.7, embedding_a), _candidate(0.1, embedding_b)])
    tracklets = builder.finish()

    assert len(tracklets) == 2
    assert [item.box.x for item in tracklets[0].observations] == [0.1, 0.4, 0.7]
    assert [item.box.x for item in tracklets[1].observations] == [0.7, 0.4, 0.1]


def test_tracklet_builder_reconnects_short_miss_without_stale_observation(
    tmp_path: Path,
) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    builder.update(1, 0, frame, [])
    builder.update(2, 0, frame, [_candidate(0.12, (1.0, 0.0))])

    tracklets = builder.finish()

    assert len(tracklets) == 1
    assert [item.time_seconds for item in tracklets[0].observations] == [0.0, 0.08]
    assert _video_frame_count(tracklets[0].mouth_video_path) == 3


def test_tracklet_builder_accepts_unambiguous_geometry_only_observation(
    tmp_path: Path,
) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    detection = _candidate(0.11, (1.0, 0.0)).detection

    builder.update(1, 0, frame, [FaceCandidate(detection, ())])
    tracklets = builder.finish()

    assert len(tracklets) == 1
    assert len(tracklets[0].observations) == 2
    assert tracklets[0].representative_embedding == pytest.approx((1.0, 0.0))


def test_tracklet_builder_does_not_start_identity_without_appearance(
    tmp_path: Path,
) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    candidate = _candidate(0.1, (1.0, 0.0))

    builder.update(0, 0, _frame(), [FaceCandidate(candidate.detection, ())])

    assert builder.finish() == ()


def test_tracklet_builder_requests_appearance_for_ambiguous_geometry(
    tmp_path: Path,
) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    builder.update(
        0,
        0,
        frame,
        [_candidate(0.1, (1.0, 0.0)), _candidate(0.7, (0.0, 1.0))],
    )

    detections = (_candidate(0.39, (1.0, 0.0)).detection,) * 2

    assert builder.needs_appearance(detections)


def test_tracklet_builder_does_not_bridge_known_different_sface_similarity(
    tmp_path: Path,
) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    different_person = (0.276, float(np.sqrt(1 - 0.276**2)))
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    builder.update(1, 0, frame, [])
    builder.update(2, 0, frame, [_candidate(0.1, different_person)])

    tracklets = builder.finish()

    assert len(tracklets) == 2


def test_tracklet_builder_does_not_drift_away_from_seed_identity(tmp_path: Path) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    embeddings = tuple(
        (float(np.cos(np.deg2rad(angle))), float(np.sin(np.deg2rad(angle))))
        for angle in (0, 40, 80)
    )

    for frame_index, embedding in enumerate(embeddings):
        builder.update(frame_index, 0, frame, [_candidate(0.1, embedding)])
    tracklets = builder.finish()

    assert len(tracklets) == 2
    assert [len(item.observations) for item in tracklets] == [2, 1]


def test_tracklet_representative_uses_high_quality_embedding_medoid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qualities = iter((1.0,) * 5 + (0.01,) * 20)
    monkeypatch.setattr(
        face_identity_module,
        "_face_quality",
        lambda crop, detection: next(qualities),
    )
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    good = (1.0, 0.0)
    degraded = (0.4, float(np.sqrt(1 - 0.4**2)))

    for frame_index in range(25):
        embedding = good if frame_index < 5 else degraded
        builder.update(frame_index, 0, frame, [_candidate(0.1, embedding)])

    representative = np.asarray(builder.finish()[0].representative_embedding)

    assert float(representative @ np.asarray(good)) > 0.99


def test_tracklet_representative_prefers_stable_nearly_equal_quality_majority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qualities = iter((1.0,) * 8 + (0.99,) * 50)
    monkeypatch.setattr(
        face_identity_module,
        "_face_quality",
        lambda crop, detection: next(qualities),
    )
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    brief_identity = (1.0, 0.0)
    stable_identity = (0.4, float(np.sqrt(1 - 0.4**2)))

    for frame_index in range(58):
        embedding = brief_identity if frame_index < 8 else stable_identity
        builder.update(frame_index, 0, frame, [_candidate(0.1, embedding)])

    representative = np.asarray(builder.finish()[0].representative_embedding)

    assert float(representative @ np.asarray(stable_identity)) > 0.99


def test_tracklet_builder_splits_after_long_miss(tmp_path: Path) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=1)
    frame = _frame()
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    builder.update(1, 0, frame, [])
    builder.update(2, 0, frame, [])
    builder.update(3, 0, frame, [_candidate(0.1, (1.0, 0.0))])

    tracklets = builder.finish()

    assert len(tracklets) == 2


def test_tracklet_builder_never_crosses_scene_cut(tmp_path: Path) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    builder.update(1, 1, frame, [_candidate(0.1, (1.0, 0.0))])

    tracklets = builder.finish()

    assert len(tracklets) == 2
    assert [item.scene_index for item in tracklets] == [0, 1]


def test_tracklet_video_stops_at_last_observed_face(tmp_path: Path) -> None:
    builder = TrackletBuilder(tmp_path, frame_rate=25.0, max_missing_frames=2)
    frame = _frame()
    builder.update(0, 0, frame, [_candidate(0.1, (1.0, 0.0))])
    for frame_index in range(1, 6):
        builder.update(frame_index, 0, frame, [])

    tracklet = builder.finish()[0]

    assert len(tracklet.observations) == 1
    assert _video_frame_count(tracklet.mouth_video_path) == 1


def test_merge_tracklets_reidentifies_person_across_scene_cut(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "tracklet-1", 0, (0.0, 0.04), (1.0, 0.0), 0.2)
    second = _tracklet(tmp_path, "tracklet-2", 1, (1.0, 1.04), (0.99, 0.05), 0.8)

    people = merge_tracklets((first, second))

    assert len(people) == 1
    assert people[0].tracklet_ids == ("tracklet-1", "tracklet-2")
    assert [item.time_seconds for item in people[0].observations] == [0.0, 0.04, 1.0, 1.04]
    assert people[0].thumbnail_path == second.thumbnail_path
    assert people[0].mouth_video_path == second.mouth_video_path


def test_merge_tracklets_never_merges_simultaneous_faces(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "tracklet-1", 0, (0.0, 1.0), (1.0, 0.0), 0.5)
    second = _tracklet(tmp_path, "tracklet-2", 0, (0.0, 1.0), (1.0, 0.0), 0.5)

    people = merge_tracklets((first, second))

    assert len(people) == 2


def test_merge_tracklets_keeps_uncertain_similarity_separate(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "tracklet-1", 0, (0.0, 0.2), (1.0, 0.0), 0.5)
    second = _tracklet(tmp_path, "tracklet-2", 1, (1.0, 1.2), (0.35, 0.94), 0.5)

    people = merge_tracklets((first, second))

    assert len(people) == 2


def test_merge_tracklets_preserves_every_stable_person(tmp_path: Path) -> None:
    tracklets = tuple(
        _tracklet(
            tmp_path,
            f"tracklet-{index}",
            0,
            (float(index), float(index) + 0.1),
            tuple(1.0 if value == index else 0.0 for value in range(4)),
            0.5,
        )
        for index in range(4)
    )

    people = merge_tracklets(tracklets)

    assert len(people) == 4
    assert [person.speaker_id for person in people] == [
        "person-0001",
        "person-0002",
        "person-0003",
        "person-0004",
    ]


def _candidate(x: float, embedding) -> FaceCandidate:
    box = FaceBox(x, 0.2, 0.2, 0.3)
    landmarks = (
        (x + 0.06, 0.30),
        (x + 0.14, 0.30),
        (x + 0.10, 0.36),
        (x + 0.07, 0.43),
        (x + 0.13, 0.43),
    )
    return FaceCandidate(FaceDetection(box, landmarks, 0.99), tuple(embedding))


def _frame() -> np.ndarray:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (30, 20), (290, 170), (200, 200, 200), -1)
    return frame


def _video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def _tracklet(
    root: Path,
    tracklet_id: str,
    scene_index: int,
    times,
    embedding,
    quality: float,
) -> FaceTracklet:
    video = root / f"{tracklet_id}.mp4"
    thumbnail = root / f"{tracklet_id}.jpg"
    video.touch()
    thumbnail.touch()
    return FaceTracklet(
        tracklet_id=tracklet_id,
        scene_index=scene_index,
        observations=tuple(
            FaceObservation(time, FaceBox(0.1, 0.2, 0.2, 0.3)) for time in times
        ),
        mouth_video_path=video,
        representative_embedding=tuple(embedding),
        thumbnail_path=thumbnail,
        quality_score=quality,
    )
