from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence, Tuple

import numpy as np
import soundfile as sf

from .domain import FaceTracklet, SpeakerTrack, TimeRange


class EnrollmentUnavailableError(RuntimeError):
    pass


class EnrollmentCandidateError(RuntimeError):
    """A single candidate span is unusable, but enrollment may continue."""


class VisibleExtractor(Protocol):
    def extract_visible_span(
        self,
        processing_wav: Path,
        tracklet: FaceTracklet,
        source_range: TimeRange,
        output_wav: Path,
    ) -> None:
        ...


class SpeechDetector(Protocol):
    def speech_ranges(self, audio: np.ndarray) -> Tuple[TimeRange, ...]:
        ...


class SpeakerEmbedder(Protocol):
    def speaker_embedding(self, audio: Sequence[float]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class VoiceEnrollment:
    person_id: str
    path: Path
    metadata_path: Path
    embedding: Tuple[float, ...]
    source_ranges: Tuple[TimeRange, ...]
    duration_seconds: float
    diagnostics: Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class _EnrollmentSpan:
    tracklet: FaceTracklet
    source_range: TimeRange
    mean_score: float


@dataclass(frozen=True)
class _SpeechCandidate:
    audio: np.ndarray
    source_range: TimeRange
    embedding: np.ndarray
    mean_active_score: float = 0.0
    face_quality: float = 0.0


@dataclass(frozen=True)
class VoiceEvidence:
    person_id: str
    candidates: Tuple[_SpeechCandidate, ...]


class EnrollmentBuilder:
    def __init__(
        self,
        extractor: VisibleExtractor,
        speech_detector: SpeechDetector,
        speaker_embedder: SpeakerEmbedder,
        *,
        minimum_seconds: float = 2.0,
        maximum_seconds: float = 10.0,
        consistency_floor: float = 0.50,
    ) -> None:
        if not 0 < minimum_seconds <= maximum_seconds:
            raise ValueError("invalid enrollment duration limits")
        if not -1 <= consistency_floor <= 1:
            raise ValueError("invalid enrollment consistency threshold")
        self.extractor = extractor
        self.speech_detector = speech_detector
        self.speaker_embedder = speaker_embedder
        self.minimum_seconds = minimum_seconds
        self.maximum_seconds = maximum_seconds
        self.consistency_floor = consistency_floor

    def build(
        self,
        person: SpeakerTrack,
        tracklets: Sequence[FaceTracklet],
        scores: Mapping[str, Sequence[float]],
        processing_wav: Path,
        output_wav: Path,
        *,
        other_person_embeddings: Sequence[Sequence[float]] = (),
    ) -> VoiceEnrollment:
        evidence = self.collect(person, tracklets, scores, processing_wav)
        return self.finalize(
            evidence,
            output_wav,
            other_person_embeddings=other_person_embeddings,
        )

    def collect(
        self,
        person: SpeakerTrack,
        tracklets: Sequence[FaceTracklet],
        scores: Mapping[str, Sequence[float]],
        processing_wav: Path,
    ) -> VoiceEvidence:
        tracklet_by_id = {item.tracklet_id: item for item in tracklets}
        if any(tracklet_id not in tracklet_by_id for tracklet_id in person.tracklet_ids):
            raise ValueError("person references an unknown tracklet")
        competing_scores_by_frame = {}
        for tracklet in tracklets:
            if tracklet.tracklet_id in person.tracklet_ids:
                continue
            for frame, score in _active_frame_scores(
                tracklet, scores[tracklet.tracklet_id]
            ).items():
                competing_scores_by_frame[frame] = max(
                    score,
                    competing_scores_by_frame.get(frame, float("-inf")),
                )

        spans = []
        for tracklet_id in person.tracklet_ids:
            tracklet = tracklet_by_id[tracklet_id]
            target_scores = _active_frame_scores(tracklet, scores[tracklet_id])
            active_frames = {
                frame
                for frame, score in target_scores.items()
                if score > competing_scores_by_frame.get(frame, float("-inf"))
            }
            for source_range in _frame_ranges(active_frames):
                if source_range.end_seconds - source_range.start_seconds < 0.25:
                    continue
                for split_range in _split_range(source_range, maximum_seconds=6.0):
                    local_start = round(
                        (split_range.start_seconds - tracklet.observations[0].time_seconds) * 25
                    )
                    local_end = local_start + round(
                        (split_range.end_seconds - split_range.start_seconds) * 25
                    )
                    span_scores = np.asarray(scores[tracklet_id][local_start:local_end])
                    spans.append(
                        _EnrollmentSpan(
                            tracklet,
                            split_range,
                            float(np.mean(span_scores)),
                        )
                    )
        spans.sort(
            key=lambda item: (
                -item.mean_score,
                -item.tracklet.quality_score,
                -(item.source_range.end_seconds - item.source_range.start_seconds),
                item.source_range.start_seconds,
            )
        )
        if not spans:
            raise EnrollmentUnavailableError("No observed active speech is available")
        available_seconds = sum(
            item.source_range.end_seconds - item.source_range.start_seconds
            for item in spans
        )
        if available_seconds < self.minimum_seconds:
            raise EnrollmentUnavailableError("At least two seconds of validated speech are required")

        spans = _bounded_spans(spans, maximum_count=64, temporal_buckets=16)
        candidates = []
        candidate_samples = 0
        maximum_candidate_samples = 60 * 16_000
        with tempfile.TemporaryDirectory(prefix="selective-hearing-enrollment-") as temporary:
            temporary_root = Path(temporary)
            for index, span in enumerate(spans):
                if len(candidates) >= 128 or candidate_samples >= maximum_candidate_samples:
                    break
                extracted = temporary_root / f"span-{index:04d}.wav"
                try:
                    self.extractor.extract_visible_span(
                        processing_wav,
                        span.tracklet,
                        span.source_range,
                        extracted,
                    )
                except EnrollmentCandidateError:
                    continue
                audio, sample_rate = sf.read(extracted, dtype="float32", always_2d=False)
                if sample_rate != 16_000 or np.asarray(audio).ndim != 1:
                    continue
                for speech_range in self.speech_detector.speech_ranges(audio):
                    start = round(speech_range.start_seconds * sample_rate)
                    end = round(speech_range.end_seconds * sample_rate)
                    speech = np.asarray(audio[start:end], dtype=np.float32)
                    if len(speech) < sample_rate // 4:
                        continue
                    source_range = TimeRange(
                        span.source_range.start_seconds + speech_range.start_seconds,
                        span.source_range.start_seconds + speech_range.end_seconds,
                    )
                    embedding = _normalized(self.speaker_embedder.speaker_embedding(speech))
                    take = min(len(speech), maximum_candidate_samples - candidate_samples)
                    if take < 16_000 // 4:
                        break
                    candidates.append(
                        _SpeechCandidate(
                            np.ascontiguousarray(speech[:take]),
                            TimeRange(
                                source_range.start_seconds,
                                source_range.start_seconds + take / 16_000,
                            ),
                            embedding,
                            span.mean_score,
                            span.tracklet.quality_score,
                        )
                    )
                    candidate_samples += take
                    if len(candidates) >= 128 or candidate_samples >= maximum_candidate_samples:
                        break

        if not candidates:
            raise EnrollmentUnavailableError("No speech remained after voice activity detection")
        return VoiceEvidence(person.speaker_id, tuple(candidates))

    def finalize(
        self,
        evidence: VoiceEvidence,
        output_wav: Path,
        *,
        other_person_embeddings: Sequence[Sequence[float]] = (),
    ) -> VoiceEnrollment:
        candidates = evidence.candidates

        accepted, medoid = self._consistent_candidates(candidates, other_person_embeddings)
        accepted.sort(
            key=lambda item: (
                -item.mean_active_score,
                -item.face_quality,
                -len(item.audio),
                item.source_range.start_seconds,
            )
        )
        max_samples = round(self.maximum_seconds * 16_000)
        selected_audio = []
        selected_ranges = []
        remaining = max_samples
        for candidate in accepted:
            if remaining <= 0:
                break
            take = min(len(candidate.audio), remaining)
            selected_audio.append(candidate.audio[:take])
            selected_ranges.append(
                TimeRange(
                    candidate.source_range.start_seconds,
                    candidate.source_range.start_seconds + take / 16_000,
                )
            )
            remaining -= take
        sample_count = sum(len(item) for item in selected_audio)
        if sample_count < round(self.minimum_seconds * 16_000):
            raise EnrollmentUnavailableError("At least two seconds of validated speech are required")

        output_wav = output_wav.expanduser().resolve()
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        combined = np.concatenate(selected_audio).astype(np.float32, copy=False)
        temporary_wav = _write_temporary_wav(output_wav, combined)
        try:
            persisted, sample_rate = sf.read(
                temporary_wav,
                dtype="float32",
                always_2d=False,
            )
            if sample_rate != 16_000 or np.asarray(persisted).ndim != 1:
                raise EnrollmentUnavailableError("Invalid persisted voice enrollment")
            persisted = np.asarray(persisted, dtype=np.float32)
            final_embedding = _normalized(
                self.speaker_embedder.speaker_embedding(persisted)
            )
            own_similarity = _cosine(final_embedding, medoid)
            if own_similarity < self.consistency_floor:
                raise EnrollmentUnavailableError(
                    "The combined voice enrollment changed identity"
                )
            others = [_normalized(value) for value in other_person_embeddings]
            if others and max(
                _cosine(final_embedding, other) for other in others
            ) >= own_similarity:
                raise EnrollmentUnavailableError(
                    "The combined voice enrollment matches another person"
                )
            temporary_wav.replace(output_wav)
        except Exception:
            temporary_wav.unlink(missing_ok=True)
            raise
        metadata_path = output_wav.with_suffix(".json")
        diagnostics = (
            ("candidate_count", str(len(candidates))),
            ("accepted_count", str(len(accepted))),
            ("consistency_floor", f"{self.consistency_floor:.2f}"),
            ("final_consistency", f"{own_similarity:.4f}"),
        )
        metadata = {
            "person_id": evidence.person_id,
            "sample_rate": 16_000,
            "duration_seconds": len(combined) / 16_000,
            "embedding": [float(value) for value in final_embedding],
            "source_ranges": [
                [item.start_seconds, item.end_seconds] for item in selected_ranges
            ],
            "diagnostics": dict(diagnostics),
        }
        _atomic_write_json(metadata_path, metadata)
        return VoiceEnrollment(
            person_id=evidence.person_id,
            path=output_wav,
            metadata_path=metadata_path,
            embedding=tuple(float(value) for value in final_embedding),
            source_ranges=tuple(selected_ranges),
            duration_seconds=len(combined) / 16_000,
            diagnostics=diagnostics,
        )

    def _consistent_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        other_person_embeddings: Sequence[Sequence[float]],
    ) -> Tuple[list, np.ndarray]:
        if not candidates:
            raise EnrollmentUnavailableError("No speech remained after voice activity detection")
        embeddings = [item.embedding for item in candidates]
        similarities = np.asarray(
            [[_cosine(first, second) for second in embeddings] for first in embeddings]
        )
        if len(candidates) == 1:
            consistency_scores = np.ones(1, dtype=np.float32)
        else:
            consistency_scores = np.asarray(
                [
                    np.median(np.delete(similarities[index], index))
                    for index in range(len(candidates))
                ],
                dtype=np.float32,
            )
        medoid_index = int(np.argmax(consistency_scores))
        medoid = embeddings[medoid_index]
        identity_floor = float(np.median(consistency_scores))
        others = [_normalized(value) for value in other_person_embeddings]
        accepted = []
        for candidate, consistency in zip(candidates, consistency_scores):
            if len(candidates) > 1 and consistency < identity_floor:
                continue
            own_similarity = _cosine(candidate.embedding, medoid)
            if own_similarity < self.consistency_floor:
                continue
            if others and max(_cosine(candidate.embedding, other) for other in others) >= own_similarity:
                continue
            accepted.append(candidate)
        return accepted, medoid


class SileroSpeechDetector:
    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self._model = load_silero_vad(onnx=True)

    def speech_ranges(self, audio: np.ndarray) -> Tuple[TimeRange, ...]:
        import torch
        from silero_vad import get_speech_timestamps

        timestamps = get_speech_timestamps(
            torch.from_numpy(np.asarray(audio, dtype=np.float32)),
            self._model,
            sampling_rate=16_000,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            speech_pad_ms=30,
        )
        return tuple(
            TimeRange(item["start"] / 16_000, item["end"] / 16_000)
            for item in timestamps
            if item["end"] > item["start"]
        )


def observed_active_ranges(
    tracklet: FaceTracklet,
    scores: Sequence[float],
    *,
    threshold: float = 0.0,
) -> Tuple[TimeRange, ...]:
    return _frame_ranges(_active_frame_indices(tracklet, scores, threshold=threshold))


def _active_frame_indices(
    tracklet: FaceTracklet,
    scores: Sequence[float],
    *,
    threshold: float = 0.0,
) -> set:
    return set(_active_frame_scores(tracklet, scores, threshold=threshold))


def _active_frame_scores(
    tracklet: FaceTracklet,
    scores: Sequence[float],
    *,
    threshold: float = 0.0,
) -> dict:
    if not tracklet.observations:
        return {}
    first_frame = round(tracklet.observations[0].time_seconds * 25)
    active = {}
    for observation in tracklet.observations:
        global_frame = round(observation.time_seconds * 25)
        local_frame = global_frame - first_frame
        if local_frame >= len(scores):
            raise ValueError("active-speaker score count does not cover observed frames")
        if float(scores[local_frame]) >= threshold:
            active[global_frame] = float(scores[local_frame])
    return active


def _frame_ranges(frame_indices: set) -> Tuple[TimeRange, ...]:
    if not frame_indices:
        return ()
    ordered = sorted(frame_indices)
    groups = []
    start = previous = ordered[0]
    for frame in ordered[1:]:
        if frame != previous + 1:
            groups.append((start, previous))
            start = frame
        previous = frame
    groups.append((start, previous))
    return tuple(TimeRange(start / 25, (end + 1) / 25) for start, end in groups)


def _split_range(source_range: TimeRange, maximum_seconds: float) -> Tuple[TimeRange, ...]:
    ranges = []
    start = source_range.start_seconds
    while start < source_range.end_seconds:
        end = min(start + maximum_seconds, source_range.end_seconds)
        ranges.append(TimeRange(start, end))
        start = end
    return tuple(ranges)


def _bounded_spans(
    spans: Sequence[_EnrollmentSpan],
    *,
    maximum_count: int,
    temporal_buckets: int,
) -> list[_EnrollmentSpan]:
    if len(spans) <= maximum_count:
        return list(spans)
    start = min(item.source_range.start_seconds for item in spans)
    end = max(item.source_range.end_seconds for item in spans)
    width = max((end - start) / temporal_buckets, 1e-9)
    buckets = [[] for _ in range(temporal_buckets)]
    for span in spans:
        index = min(int((span.source_range.start_seconds - start) / width), temporal_buckets - 1)
        buckets[index].append(span)
    selected = []
    while len(selected) < maximum_count:
        added = False
        for bucket in buckets:
            if bucket and len(selected) < maximum_count:
                selected.append(bucket.pop(0))
                added = True
        if not added:
            break
    return selected


def _normalized(value: Sequence[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if not len(array) or not np.all(np.isfinite(array)) or norm <= 1e-12:
        raise EnrollmentUnavailableError("Speaker encoder produced an invalid embedding")
    return array / norm


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    return float(np.dot(_normalized(first), _normalized(second)))


def _write_temporary_wav(path: Path, audio: np.ndarray) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}.", suffix=".wav", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        sf.write(temporary_path, audio, 16_000, subtype="FLOAT")
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return temporary_path


def _atomic_write_json(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
        encoding="utf-8",
    ) as temporary:
        json.dump(payload, temporary, indent=2, sort_keys=True, allow_nan=False)
        temporary.write("\n")
        temporary.flush()
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
