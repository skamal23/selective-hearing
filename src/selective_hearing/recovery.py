from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

from .association import FaceVoiceAssociation
from .diarization import Diarization
from .domain import FaceTracklet, SpeakerTrack


@dataclass(frozen=True, order=True)
class RecoveryQuality:
    ready_count: int
    evidence_seconds: float
    mean_purity: float
    mean_margin: float
    inverse_speaker_count: int


def rank_association_people(
    people: Sequence[SpeakerTrack],
    tracklets: Sequence[FaceTracklet],
    *,
    minimum_evidence_seconds: float,
    maximum_people: int = 8,
) -> Tuple[SpeakerTrack, ...]:
    if maximum_people < 1:
        raise ValueError("maximum association people must be positive")
    ranked = _ranked_people(
        people,
        tracklets,
        minimum_evidence_seconds=minimum_evidence_seconds,
    )

    return tuple(item[2] for item in ranked[:maximum_people])


def plausible_speaker_count(
    people: Sequence[SpeakerTrack],
    tracklets: Sequence[FaceTracklet],
    *,
    minimum_evidence_seconds: float,
    relative_prominence: float = 0.20,
    maximum_people: int = 6,
) -> int:
    if not 0 < relative_prominence <= 1:
        raise ValueError("relative prominence must be between zero and one")
    if maximum_people < 1:
        raise ValueError("maximum plausible people must be positive")
    ranked = _ranked_people(
        people,
        tracklets,
        minimum_evidence_seconds=minimum_evidence_seconds,
    )
    if not ranked:
        return 0
    threshold = ranked[0][0] * relative_prominence
    return min(sum(score + 1e-12 >= threshold for score, _, _ in ranked), maximum_people)


def retry_speaker_counts(
    automatic_count: int,
    *,
    plausible_people: int,
    maximum_speakers: int = 6,
    maximum_retries: int = 3,
) -> Tuple[int, ...]:
    if automatic_count < 1 or plausible_people < 0:
        raise ValueError("speaker and people counts must be non-negative")
    if maximum_speakers < 1 or maximum_retries < 0:
        raise ValueError("recovery limits must be non-negative")
    upper = min(
        plausible_people,
        maximum_speakers,
        automatic_count + maximum_retries,
    )
    return tuple(range(automatic_count + 1, upper + 1))


def candidate_quality(
    diarization: Diarization,
    associations: Sequence[FaceVoiceAssociation],
) -> RecoveryQuality:
    ready = tuple(item for item in associations if item.status == "ready")
    count = len(ready)
    return RecoveryQuality(
        ready_count=count,
        evidence_seconds=sum(item.evidence_seconds for item in ready),
        mean_purity=sum(item.purity for item in ready) / count if count else 0.0,
        mean_margin=sum(item.margin for item in ready) / count if count else 0.0,
        inverse_speaker_count=-len(diarization.speaker_ids),
    )


def _ranked_people(
    people: Sequence[SpeakerTrack],
    tracklets: Sequence[FaceTracklet],
    *,
    minimum_evidence_seconds: float,
):
    if minimum_evidence_seconds <= 0:
        raise ValueError("minimum evidence duration must be positive")
    tracklet_by_id = {item.tracklet_id: item for item in tracklets}
    ranked = []
    for person in people:
        visible_seconds = len(person.observations) / 25
        if visible_seconds + 1e-6 < minimum_evidence_seconds:
            continue
        areas = [
            observation.box.width * observation.box.height
            for observation in person.observations
        ]
        mean_area = sum(areas) / len(areas) if areas else 0.0
        qualities = [
            tracklet_by_id[tracklet_id].quality_score
            for tracklet_id in person.tracklet_ids
            if tracklet_id in tracklet_by_id
        ]
        mean_quality = sum(qualities) / len(qualities) if qualities else 0.0
        prominence = visible_seconds * math.sqrt(max(mean_area, 0.0)) * (
            1.0 + max(mean_quality, 0.0)
        )
        ranked.append((prominence, person.speaker_id, person))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked
