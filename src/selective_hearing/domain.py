from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Optional, Tuple

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_VOICE_STATUSES = frozenset({"ready", "unavailable", "legacy"})


def _require_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def _validate_observations(observations: Tuple["FaceObservation", ...]) -> None:
    times = tuple(item.time_seconds for item in observations)
    if any(current <= previous for previous, current in zip(times, times[1:])):
        raise ValueError("face observations must have strictly increasing times")


def _validate_activity(activity: Tuple["TimeRange", ...]) -> None:
    for previous, current in zip(activity, activity[1:]):
        if current.start_seconds < previous.end_seconds:
            raise ValueError("activity ranges must be sorted and non-overlapping")


@dataclass(frozen=True)
class AudioStreamInfo:
    index: int
    start_time_seconds: float
    sample_rate: int
    channels: int
    is_default: bool

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or self.index < 0:
            raise ValueError("audio stream index must be a non-negative integer")
        if not math.isfinite(self.start_time_seconds):
            raise ValueError("audio stream start time must be finite")
        if self.sample_rate <= 0 or self.channels <= 0:
            raise ValueError("audio stream format must be positive")


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    frame_rate: float
    container_start_time_seconds: float
    start_time_seconds: float
    duration_seconds: float
    has_audio: bool
    audio_stream: Optional[AudioStreamInfo] = None


@dataclass(frozen=True)
class FaceBox:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.width, self.height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("face box values must be finite")
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("face box values must be between 0 and 1")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("face box dimensions must be positive")
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("face box must fit inside the video")


@dataclass(frozen=True)
class FaceObservation:
    time_seconds: float
    box: FaceBox

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_seconds) or self.time_seconds < 0:
            raise ValueError("face observation time must be finite and non-negative")


@dataclass(frozen=True)
class TimeRange:
    start_seconds: float
    end_seconds: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.start_seconds) or not math.isfinite(self.end_seconds):
            raise ValueError("time range values must be finite")
        if self.start_seconds < 0:
            raise ValueError("time range start must be non-negative")
        if self.start_seconds >= self.end_seconds:
            raise ValueError("time range start must be before its end")


@dataclass(frozen=True)
class FaceTracklet:
    tracklet_id: str
    scene_index: int
    observations: Tuple[FaceObservation, ...]
    mouth_video_path: Path
    representative_embedding: Tuple[float, ...] = field(default_factory=tuple)
    thumbnail_path: Optional[Path] = None
    quality_score: float = 0.0

    def __post_init__(self) -> None:
        _require_id(self.tracklet_id, "tracklet ID")
        if isinstance(self.scene_index, bool) or self.scene_index < 0:
            raise ValueError("scene index must be a non-negative integer")
        _validate_observations(self.observations)
        if any(not math.isfinite(value) for value in self.representative_embedding):
            raise ValueError("tracklet embedding must contain finite values")
        if self.representative_embedding and math.isclose(
            sum(value * value for value in self.representative_embedding), 0.0
        ):
            raise ValueError("tracklet embedding must not be zero")
        if not math.isfinite(self.quality_score) or self.quality_score < 0:
            raise ValueError("tracklet quality score must be finite and non-negative")


@dataclass(frozen=True)
class SpeakerTrack:
    speaker_id: str
    observations: Tuple[FaceObservation, ...]
    mouth_video_path: Path
    tracklet_ids: Tuple[str, ...] = field(default_factory=tuple)
    activity: Tuple[TimeRange, ...] = field(default_factory=tuple)
    thumbnail_path: Optional[Path] = None
    enrollment_audio_path: Optional[Path] = None
    voice_status: str = "legacy"
    identity_confidence: Optional[float] = None
    audio_speaker_id: Optional[str] = None
    association_evidence_seconds: float = 0.0
    association_purity: float = 0.0
    association_margin: float = 0.0
    association_reason: Optional[str] = None

    def __post_init__(self) -> None:
        _require_id(self.speaker_id, "speaker ID")
        _validate_observations(self.observations)
        if len(set(self.tracklet_ids)) != len(self.tracklet_ids):
            raise ValueError("speaker tracklet IDs must be unique")
        for tracklet_id in self.tracklet_ids:
            _require_id(tracklet_id, "tracklet ID")
        _validate_activity(self.activity)
        if self.voice_status not in _VOICE_STATUSES:
            raise ValueError(f"unknown voice status: {self.voice_status}")
        if self.identity_confidence is not None and (
            not math.isfinite(self.identity_confidence)
            or self.identity_confidence < 0
            or self.identity_confidence > 1
        ):
            raise ValueError("identity confidence must be finite and between zero and one")
        if self.audio_speaker_id is not None:
            _require_id(self.audio_speaker_id, "audio speaker ID")
        if not math.isfinite(self.association_evidence_seconds) or self.association_evidence_seconds < 0:
            raise ValueError("association evidence must be finite and non-negative")
        for value, label in (
            (self.association_purity, "association purity"),
            (self.association_margin, "association margin"),
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{label} must be finite and between zero and one")
        if self.association_reason is not None:
            _require_id(self.association_reason, "association reason")


@dataclass(frozen=True)
class AudioTrack:
    track_id: str
    label: str
    path: Path
    speaker_id: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.track_id, "audio track ID")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("audio track label must be a non-empty string")
        if self.speaker_id is not None:
            _require_id(self.speaker_id, "speaker ID")


@dataclass(frozen=True)
class ProcessingMetadata:
    pipeline_version: str
    created_at_utc: str
    model_hashes: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    artifact_hashes: Tuple[Tuple[str, str], ...] = field(default_factory=tuple)
    journal_path: Optional[Path] = None

    def __post_init__(self) -> None:
        _require_id(self.pipeline_version, "pipeline version")
        _require_id(self.created_at_utc, "creation timestamp")
        names = []
        for name, digest in self.model_hashes:
            _require_id(name, "model name")
            if not _SHA256_PATTERN.fullmatch(digest):
                raise ValueError("model hashes must be lowercase SHA-256 values")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        paths = []
        for path, digest in self.artifact_hashes:
            relative = PurePosixPath(path)
            if (
                not isinstance(path, str)
                or not path
                or relative.is_absolute()
                or any(part in ("", ".", "..") for part in relative.parts)
            ):
                raise ValueError("artifact paths must be safe relative paths")
            if not _SHA256_PATTERN.fullmatch(digest):
                raise ValueError("artifact hashes must be lowercase SHA-256 values")
            paths.append(path)
        if len(set(paths)) != len(paths):
            raise ValueError("artifact paths must be unique")


@dataclass(frozen=True)
class PreparedProject:
    root: Path
    source_video: Path
    duration_seconds: float
    speakers: Tuple[SpeakerTrack, ...] = field(default_factory=tuple)
    audio_tracks: Tuple[AudioTrack, ...] = field(default_factory=tuple)
    tracklets: Tuple[FaceTracklet, ...] = field(default_factory=tuple)
    processing: Optional[ProcessingMetadata] = None
    diarization_path: Optional[Path] = None
    version: int = 2

    def __post_init__(self) -> None:
        if self.version not in (1, 2, 3):
            raise ValueError("project version must be 1, 2, or 3")
        if not math.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("project duration must be finite and positive")
