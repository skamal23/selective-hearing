from __future__ import annotations

from pathlib import Path

from selective_hearing.association import FaceVoiceAssociation
from selective_hearing.diarization import Diarization
from selective_hearing.domain import FaceBox, FaceObservation, FaceTracklet, SpeakerTrack
from selective_hearing.recovery import (
    candidate_quality,
    plausible_speaker_count,
    rank_association_people,
    retry_speaker_counts,
)


def _person(
    tmp_path: Path,
    person_id: str,
    *,
    seconds: float,
    area: float,
    quality: float = 0.5,
) -> tuple[SpeakerTrack, FaceTracklet]:
    side = area**0.5
    observations = tuple(
        FaceObservation(index / 25, FaceBox(0.1, 0.1, side, side))
        for index in range(round(seconds * 25))
    )
    tracklet = FaceTracklet(
        f"tracklet-{person_id}",
        0,
        observations,
        tmp_path / f"{person_id}.mp4",
        representative_embedding=(1.0, 0.0),
        quality_score=quality,
    )
    person = SpeakerTrack(
        person_id,
        observations,
        tracklet.mouth_video_path,
        tracklet_ids=(tracklet.tracklet_id,),
        voice_status="unavailable",
    )
    return person, tracklet


def _association(person_id: str, *, ready: bool, evidence: float) -> FaceVoiceAssociation:
    return FaceVoiceAssociation(
        person_id,
        "S1" if ready else None,
        "ready" if ready else "unavailable",
        "accepted" if ready else "insufficient-evidence",
        evidence,
        0.9 if ready else 0.0,
        0.8 if ready else 0.0,
        evidence,
    )


def _diarization(speaker_count: int) -> Diarization:
    return Diarization(
        10.0,
        tuple(f"S{index}" for index in range(1, speaker_count + 1)),
        (),
        "fake",
        "1",
        0.1,
    )


def test_rank_association_people_prefers_sustained_foreground_faces(
    tmp_path: Path,
) -> None:
    foreground, foreground_track = _person(
        tmp_path, "foreground", seconds=6.0, area=0.04
    )
    background, background_track = _person(
        tmp_path, "background", seconds=12.0, area=0.001
    )
    short, short_track = _person(tmp_path, "short", seconds=0.8, area=0.09)

    ranked = rank_association_people(
        (background, short, foreground),
        (background_track, short_track, foreground_track),
        minimum_evidence_seconds=1.5,
        maximum_people=2,
    )

    assert [person.speaker_id for person in ranked] == ["foreground", "background"]


def test_rank_association_people_is_bounded_and_deterministic(tmp_path: Path) -> None:
    values = [
        _person(tmp_path, f"person-{index}", seconds=4.0, area=0.01)
        for index in range(10)
    ]

    ranked = rank_association_people(
        tuple(person for person, _ in reversed(values)),
        tuple(tracklet for _, tracklet in values),
        minimum_evidence_seconds=1.5,
        maximum_people=8,
    )

    assert len(ranked) == 8
    assert [person.speaker_id for person in ranked] == [
        f"person-{index}" for index in range(8)
    ]


def test_plausible_speaker_count_ignores_weak_background_faces(tmp_path: Path) -> None:
    strong = [
        _person(tmp_path, f"strong-{index}", seconds=8.0, area=area)
        for index, area in enumerate((0.04, 0.03, 0.02))
    ]
    weak = [
        _person(tmp_path, f"weak-{index}", seconds=8.0, area=0.0004)
        for index in range(4)
    ]
    values = strong + weak

    count = plausible_speaker_count(
        tuple(person for person, _ in values),
        tuple(tracklet for _, tracklet in values),
        minimum_evidence_seconds=1.5,
    )

    assert count == 3


def test_retry_speaker_counts_are_bounded_by_visual_hint_and_work_cap() -> None:
    assert retry_speaker_counts(2, plausible_people=8) == (3, 4, 5)
    assert retry_speaker_counts(4, plausible_people=5) == (5,)
    assert retry_speaker_counts(4, plausible_people=4) == ()
    assert retry_speaker_counts(5, plausible_people=12) == (6,)


def test_candidate_quality_prioritizes_reliable_matches_then_confidence() -> None:
    one_match = candidate_quality(
        _diarization(2),
        (_association("person-1", ready=True, evidence=5.0),),
    )
    two_matches = candidate_quality(
        _diarization(4),
        (
            _association("person-1", ready=True, evidence=2.0),
            _association("person-2", ready=True, evidence=2.0),
        ),
    )
    same_matches_fewer_clusters = candidate_quality(
        _diarization(3),
        (
            _association("person-1", ready=True, evidence=2.0),
            _association("person-2", ready=True, evidence=2.0),
        ),
    )

    assert two_matches > one_match
    assert same_matches_fewer_clusters > two_matches
