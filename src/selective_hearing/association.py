from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .diarization import Diarization, DiarizedSegment
from .domain import FaceTracklet, SpeakerTrack, TimeRange


@dataclass(frozen=True)
class AssociationConfig:
    maximum_windows_per_pair: int = 2
    maximum_window_seconds: float = 6.0
    minimum_window_seconds: float = 0.40
    minimum_evidence_seconds: float = 1.50
    minimum_purity: float = 0.70
    minimum_margin: float = 0.25

    def __post_init__(self) -> None:
        if self.maximum_windows_per_pair < 1:
            raise ValueError("association must allow at least one window")
        if not 0 < self.minimum_window_seconds <= self.maximum_window_seconds:
            raise ValueError("invalid association window duration")
        if self.minimum_evidence_seconds <= 0:
            raise ValueError("minimum association evidence must be positive")
        if not 0 <= self.minimum_purity <= 1 or not 0 <= self.minimum_margin <= 1:
            raise ValueError("association confidence gates must be between zero and one")


@dataclass(frozen=True)
class AssociationWindow:
    tracklet_id: str
    audio_speaker_id: str
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class FaceVoiceAssociation:
    person_id: str
    audio_speaker_id: str | None
    status: str
    reason: str
    evidence_seconds: float
    purity: float
    margin: float
    score: float


WindowScorer = Callable[[AssociationWindow], Sequence[float]]


def candidate_windows(
    tracklets: Sequence[FaceTracklet],
    diarization: Diarization,
    *,
    maximum_per_pair: int = 4,
    maximum_seconds: float = 6.0,
    minimum_seconds: float = 0.40,
) -> Tuple[AssociationWindow, ...]:
    if maximum_per_pair < 1 or not 0 < minimum_seconds <= maximum_seconds:
        raise ValueError("invalid candidate-window limits")
    clean = _clean_speaker_ranges(diarization.segments)
    by_pair: Dict[Tuple[str, str], list[AssociationWindow]] = {}
    for tracklet in tracklets:
        visible = _visible_ranges(tracklet)
        for speaker_id, speech_ranges in clean.items():
            intersections = []
            for face_range in visible:
                for speech_range in speech_ranges:
                    start = max(face_range.start_seconds, speech_range.start_seconds)
                    end = min(face_range.end_seconds, speech_range.end_seconds)
                    if end - start >= minimum_seconds:
                        intersections.extend(
                            _split_window(start, end, maximum_seconds=maximum_seconds)
                        )
            valid = [item for item in intersections if item[1] - item[0] >= minimum_seconds]
            if not valid:
                continue
            selected = _distributed_selection(valid, maximum_per_pair)
            by_pair[(tracklet.tracklet_id, speaker_id)] = [
                AssociationWindow(tracklet.tracklet_id, speaker_id, start, end)
                for start, end in selected
            ]
    return tuple(
        item
        for key in sorted(by_pair)
        for item in sorted(by_pair[key], key=lambda value: value.start_seconds)
    )


def associate_faces_to_voices(
    people: Sequence[SpeakerTrack],
    tracklets: Sequence[FaceTracklet],
    diarization: Diarization,
    scorer: WindowScorer,
    *,
    config: AssociationConfig = AssociationConfig(),
) -> Tuple[FaceVoiceAssociation, ...]:
    tracklet_to_person = {}
    for person in people:
        for tracklet_id in person.tracklet_ids:
            if tracklet_id in tracklet_to_person:
                raise ValueError(f"tracklet belongs to multiple people: {tracklet_id}")
            tracklet_to_person[tracklet_id] = person.speaker_id
    tracklet_by_id = {item.tracklet_id: item for item in tracklets}
    if set(tracklet_to_person) - set(tracklet_by_id):
        raise ValueError("person references an unknown tracklet")

    windows = candidate_windows(
        tracklets,
        diarization,
        maximum_per_pair=config.maximum_windows_per_pair,
        maximum_seconds=config.maximum_window_seconds,
        minimum_seconds=config.minimum_window_seconds,
    )
    grouped_windows: Dict[Tuple[str, str], list[AssociationWindow]] = {}
    for window in windows:
        person_id = tracklet_to_person.get(window.tracklet_id)
        if person_id is not None:
            grouped_windows.setdefault((person_id, window.audio_speaker_id), []).append(window)
    windows = tuple(
        item
        for key in sorted(grouped_windows)
        for item in _select_person_windows(
            grouped_windows[key],
            tracklet_by_id,
            config.maximum_windows_per_pair,
        )
    )
    evidence: Dict[Tuple[str, str], float] = {}
    weights: Dict[Tuple[str, str], float] = {}
    for window in windows:
        person_id = tracklet_to_person.get(window.tracklet_id)
        if person_id is None:
            continue
        scores = np.asarray(tuple(scorer(window)), dtype=np.float64)
        if scores.ndim != 1 or not len(scores) or not np.all(np.isfinite(scores)):
            raise ValueError("active-speaker scorer returned invalid window scores")
        frame_seconds = window.duration_seconds / len(scores)
        positive = scores > 0.0
        key = (person_id, window.audio_speaker_id)
        evidence[key] = evidence.get(key, 0.0) + float(np.sum(positive)) * frame_seconds
        confidence = 1.0 / (1.0 + np.exp(-np.clip(scores[positive], -30.0, 30.0)))
        weights[key] = weights.get(key, 0.0) + float(np.sum(confidence)) * frame_seconds

    person_ids = tuple(item.speaker_id for item in people)
    speaker_ids = diarization.speaker_ids
    matrix = np.zeros((len(person_ids), len(speaker_ids)), dtype=np.float64)
    for row, person_id in enumerate(person_ids):
        for column, speaker_id in enumerate(speaker_ids):
            matrix[row, column] = weights.get((person_id, speaker_id), 0.0)

    eligible = np.zeros_like(matrix)
    pair_metrics = {}
    for row, person_id in enumerate(person_ids):
        for column, speaker_id in enumerate(speaker_ids):
            metrics = _association_metrics(
                matrix[row],
                column,
                evidence.get((person_id, speaker_id), 0.0),
                config,
            )
            pair_metrics[(row, column)] = metrics
            if metrics[3] == "accepted":
                eligible[row, column] = matrix[row, column]

    assignment: Dict[str, str] = {}
    if len(person_ids) and len(speaker_ids):
        padded = np.zeros((len(person_ids), len(speaker_ids) + len(person_ids)))
        padded[:, : len(speaker_ids)] = eligible
        rows, columns = linear_sum_assignment(-padded)
        for row, column in zip(rows, columns):
            if column < len(speaker_ids) and padded[row, column] > 0:
                assignment[person_ids[row]] = speaker_ids[column]

    results = []
    for row, person_id in enumerate(person_ids):
        speaker_id = assignment.get(person_id)
        if speaker_id is None:
            if len(speaker_ids) and float(np.max(matrix[row])) > 0:
                column = int(np.argmax(matrix[row]))
                selected_evidence, purity, margin, reason = pair_metrics[(row, column)]
                if reason == "accepted":
                    reason = "no-unique-voice"
                score = float(matrix[row, column])
            else:
                selected_evidence, purity, margin, reason, score = (
                    0.0,
                    0.0,
                    0.0,
                    "no-unique-voice",
                    0.0,
                )
            results.append(
                FaceVoiceAssociation(
                    person_id,
                    None,
                    "unavailable",
                    reason,
                    selected_evidence,
                    purity,
                    margin,
                    score,
                )
            )
            continue
        column = speaker_ids.index(speaker_id)
        selected_score = float(matrix[row, column])
        selected_evidence, purity, margin, reason = pair_metrics[(row, column)]
        results.append(
            FaceVoiceAssociation(
                person_id,
                speaker_id,
                "ready",
                reason,
                selected_evidence,
                purity,
                margin,
                selected_score,
            )
        )
    return tuple(results)


def _association_metrics(
    row: np.ndarray,
    column: int,
    evidence_seconds: float,
    config: AssociationConfig,
) -> Tuple[float, float, float, str]:
    selected_score = float(row[column])
    total = float(np.sum(row))
    purity = selected_score / total if total > 0 else 0.0
    alternatives = np.delete(row, column)
    runner_up = float(np.max(alternatives)) if len(alternatives) else 0.0
    margin = (selected_score - runner_up) / selected_score if selected_score > 0 else 0.0
    reason = "accepted"
    if evidence_seconds < config.minimum_evidence_seconds:
        reason = "insufficient-evidence"
    elif purity < config.minimum_purity:
        reason = "low-purity"
    elif margin < config.minimum_margin:
        reason = "low-margin"
    return evidence_seconds, purity, margin, reason


def _visible_ranges(tracklet: FaceTracklet, maximum_gap_seconds: float = 0.12) -> Tuple[TimeRange, ...]:
    if not tracklet.observations:
        return ()
    ranges = []
    start = tracklet.observations[0].time_seconds
    previous = start
    for observation in tracklet.observations[1:]:
        if observation.time_seconds - previous > maximum_gap_seconds:
            ranges.append(TimeRange(start, previous + 1 / 25))
            start = observation.time_seconds
        previous = observation.time_seconds
    ranges.append(TimeRange(start, previous + 1 / 25))
    return tuple(ranges)


def _clean_speaker_ranges(
    segments: Sequence[DiarizedSegment],
) -> Mapping[str, Tuple[TimeRange, ...]]:
    result: Dict[str, list[TimeRange]] = {}
    for segment in segments:
        remaining = [(segment.start_seconds, segment.end_seconds)]
        for other in segments:
            if other.speaker_id == segment.speaker_id:
                continue
            remaining = _subtract_ranges(remaining, other.start_seconds, other.end_seconds)
        for start, end in remaining:
            if end > start:
                result.setdefault(segment.speaker_id, []).append(TimeRange(start, end))
    return {speaker: _merge_ranges(ranges) for speaker, ranges in result.items()}


def _merge_ranges(ranges: Sequence[TimeRange]) -> Tuple[TimeRange, ...]:
    merged = []
    for item in sorted(ranges, key=lambda value: value.start_seconds):
        if merged and item.start_seconds <= merged[-1].end_seconds:
            merged[-1] = TimeRange(
                merged[-1].start_seconds,
                max(merged[-1].end_seconds, item.end_seconds),
            )
        else:
            merged.append(item)
    return tuple(merged)


def _subtract_ranges(ranges, cut_start: float, cut_end: float):
    result = []
    for start, end in ranges:
        if cut_end <= start or cut_start >= end:
            result.append((start, end))
            continue
        if cut_start > start:
            result.append((start, min(cut_start, end)))
        if cut_end < end:
            result.append((max(cut_end, start), end))
    return result


def _split_window(start: float, end: float, *, maximum_seconds: float):
    result = []
    current = start
    while current < end:
        following = min(current + maximum_seconds, end)
        result.append((current, following))
        current = following
    return result


def _distributed_selection(values, maximum_count: int):
    if len(values) <= maximum_count:
        return values
    indices = np.linspace(0, len(values) - 1, maximum_count)
    return [values[int(round(index))] for index in indices]


def _select_person_windows(
    windows: Sequence[AssociationWindow],
    tracklets: Mapping[str, FaceTracklet],
    maximum_count: int,
) -> Tuple[AssociationWindow, ...]:
    ranked = sorted(
        windows,
        key=lambda item: (
            -tracklets[item.tracklet_id].quality_score,
            -item.duration_seconds,
            item.start_seconds,
            item.tracklet_id,
        ),
    )
    if len(ranked) <= maximum_count:
        return tuple(sorted(ranked, key=lambda item: item.start_seconds))
    # Take the strongest candidate from separate temporal buckets.
    chronological = sorted(windows, key=lambda item: (item.start_seconds, item.tracklet_id))
    buckets = np.array_split(np.asarray(chronological, dtype=object), maximum_count)
    selected = [
        min(
            bucket.tolist(),
            key=lambda item: (
                -tracklets[item.tracklet_id].quality_score,
                -item.duration_seconds,
                item.start_seconds,
            ),
        )
        for bucket in buckets
        if len(bucket)
    ]
    return tuple(sorted(selected, key=lambda item: item.start_seconds))
