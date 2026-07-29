from __future__ import annotations

from pathlib import Path

from selective_hearing.association import (
    AssociationConfig,
    AssociationWindow,
    associate_faces_to_voices,
    candidate_windows,
)
from selective_hearing.diarization import Diarization, DiarizedSegment
from selective_hearing.domain import (
    FaceBox,
    FaceObservation,
    FaceTracklet,
    SpeakerTrack,
)


def _tracklet(tmp_path: Path, name: str, start: float, end: float) -> FaceTracklet:
    observations = tuple(
        FaceObservation(start + index / 25, FaceBox(0.1, 0.1, 0.2, 0.3))
        for index in range(round((end - start) * 25) + 1)
    )
    return FaceTracklet(name, 0, observations, tmp_path / f"{name}.mp4")


def _person(name: str, *tracklets: FaceTracklet) -> SpeakerTrack:
    return SpeakerTrack(
        name,
        tuple(item for tracklet in tracklets for item in tracklet.observations),
        tracklets[0].mouth_video_path,
        tracklet_ids=tuple(item.tracklet_id for item in tracklets),
        voice_status="unavailable",
    )


def _diarization(*segments: DiarizedSegment) -> Diarization:
    speakers = tuple(sorted({item.speaker_id for item in segments}))
    return Diarization(20.0, speakers, segments, "FluidAudio", "0.12.6", 0.1)


def test_candidate_windows_use_only_clean_visible_speech_and_are_bounded(
    tmp_path: Path,
) -> None:
    face = _tracklet(tmp_path, "t1", 0.0, 18.0)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 14.0),
        DiarizedSegment("S2", 5.0, 7.0),
        DiarizedSegment("S2", 15.0, 20.0),
    )

    windows = candidate_windows((face,), diarization, maximum_per_pair=3)

    s1 = [item for item in windows if item.audio_speaker_id == "S1"]
    assert s1
    assert all(item.end_seconds - item.start_seconds <= 6.0 for item in windows)
    assert all(not (item.start_seconds < 7.0 and item.end_seconds > 5.0) for item in s1)
    assert len(s1) <= 3


def test_association_accepts_two_clear_one_to_one_matches(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "t1", 0.0, 8.0)
    second = _tracklet(tmp_path, "t2", 0.0, 8.0)
    people = (_person("person-1", first), _person("person-2", second))
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 4.0),
        DiarizedSegment("S2", 4.0, 8.0),
    )

    def score(window: AssociationWindow) -> tuple[float, ...]:
        positive = (window.tracklet_id, window.audio_speaker_id) in {
            ("t1", "S1"),
            ("t2", "S2"),
        }
        return (2.0 if positive else -2.0,) * round(window.duration_seconds * 25)

    result = associate_faces_to_voices(people, (first, second), diarization, score)

    assert [(item.person_id, item.audio_speaker_id) for item in result] == [
        ("person-1", "S1"),
        ("person-2", "S2"),
    ]
    assert all(item.status == "ready" for item in result)


def test_association_rejects_ambiguous_face(tmp_path: Path) -> None:
    face = _tracklet(tmp_path, "t1", 0.0, 8.0)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 4.0),
        DiarizedSegment("S2", 4.0, 8.0),
    )

    result = associate_faces_to_voices(
        (_person("person-1", face),),
        (face,),
        diarization,
        lambda window: (1.0,) * round(window.duration_seconds * 25),
    )

    assert result[0].status == "unavailable"
    assert result[0].audio_speaker_id is None
    assert result[0].reason in {"low-purity", "low-margin"}


def test_association_rejects_short_cameo_even_with_positive_score(tmp_path: Path) -> None:
    face = _tracklet(tmp_path, "t1", 0.0, 0.8)
    diarization = _diarization(DiarizedSegment("S1", 0.0, 0.8))

    result = associate_faces_to_voices(
        (_person("person-1", face),),
        (face,),
        diarization,
        lambda window: (3.0,) * round(window.duration_seconds * 25),
    )

    assert result[0].status == "unavailable"
    assert result[0].reason == "insufficient-evidence"


def test_assignment_does_not_give_one_voice_to_two_faces(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "t1", 0.0, 4.0)
    second = _tracklet(tmp_path, "t2", 0.0, 4.0)
    diarization = _diarization(DiarizedSegment("S1", 0.0, 4.0))

    def score(window: AssociationWindow) -> tuple[float, ...]:
        value = 3.0 if window.tracklet_id == "t1" else 1.0
        return (value,) * round(window.duration_seconds * 25)

    result = associate_faces_to_voices(
        (_person("person-1", first), _person("person-2", second)),
        (first, second),
        diarization,
        score,
    )

    assert result[0].audio_speaker_id == "S1"
    assert result[1].status == "unavailable"


def test_short_cameo_cannot_reserve_voice_from_valid_face(tmp_path: Path) -> None:
    cameo = _tracklet(tmp_path, "cameo", 0.0, 0.8)
    valid = _tracklet(tmp_path, "valid", 1.0, 4.0)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 0.8),
        DiarizedSegment("S1", 1.0, 4.0),
    )

    def score(window: AssociationWindow) -> tuple[float, ...]:
        value = 8.0 if window.tracklet_id == "cameo" else 1.0
        return (value,) * round(window.duration_seconds * 25)

    result = associate_faces_to_voices(
        (_person("cameo-person", cameo), _person("valid-person", valid)),
        (cameo, valid),
        diarization,
        score,
    )

    assert result[0].status == "unavailable"
    assert result[1].audio_speaker_id == "S1"


def test_association_work_is_capped_per_pair(tmp_path: Path) -> None:
    face = _tracklet(tmp_path, "t1", 0.0, 18.0)
    diarization = _diarization(DiarizedSegment("S1", 0.0, 18.0))
    calls = []

    def score(window: AssociationWindow) -> tuple[float, ...]:
        calls.append(window)
        return (2.0,) * round(window.duration_seconds * 25)

    associate_faces_to_voices(
        (_person("person-1", face),),
        (face,),
        diarization,
        score,
        config=AssociationConfig(maximum_windows_per_pair=2),
    )

    assert len(calls) == 2
    assert sum(item.duration_seconds for item in calls) <= 12.0


def test_association_cap_applies_across_one_persons_tracklets(tmp_path: Path) -> None:
    first = _tracklet(tmp_path, "t1", 0.0, 8.0)
    second = _tracklet(tmp_path, "t2", 10.0, 18.0)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 8.0),
        DiarizedSegment("S1", 10.0, 18.0),
    )
    calls = []

    associate_faces_to_voices(
        (_person("person-1", first, second),),
        (first, second),
        diarization,
        lambda window: calls.append(window) or (2.0,) * round(window.duration_seconds * 25),
        config=AssociationConfig(maximum_windows_per_pair=2),
    )

    assert len(calls) == 2
