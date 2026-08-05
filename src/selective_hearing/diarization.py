from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Protocol, Sequence, Tuple


class DiarizationError(RuntimeError):
    pass


class Cancellation(Protocol):
    def is_cancelled(self) -> bool:
        ...


@dataclass(frozen=True)
class DiarizedSegment:
    speaker_id: str
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class Diarization:
    duration_seconds: float
    speaker_ids: Tuple[str, ...]
    segments: Tuple[DiarizedSegment, ...]
    engine: str
    engine_version: str
    processing_seconds: float


Runner = Callable[..., subprocess.CompletedProcess]


class FluidAudioDiarizer:
    def __init__(
        self,
        helper_path: Path,
        *,
        timeout_seconds: float = 30 * 60,
        runner: Runner = subprocess.run,
    ) -> None:
        self.helper_path = helper_path.expanduser().resolve()
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    def diarize(
        self,
        audio_path: Path,
        duration_seconds: float,
        *,
        speaker_count: int | None = None,
        cancellation: Optional[Cancellation] = None,
    ) -> Diarization:
        if cancellation is not None and cancellation.is_cancelled():
            raise DiarizationError("Diarization was cancelled")
        audio_path = audio_path.expanduser().resolve()
        if not self.helper_path.is_file():
            raise DiarizationError(
                "FluidAudio helper is missing. Run scripts/bootstrap.sh first."
            )
        if not audio_path.is_file():
            raise DiarizationError(f"Diarization audio does not exist: {audio_path}")
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("audio duration must be finite and positive")
        if speaker_count is not None and (
            isinstance(speaker_count, bool) or not 1 <= speaker_count <= 32
        ):
            raise ValueError("speaker count must be an integer between 1 and 32")

        with tempfile.TemporaryDirectory(prefix="selective-hearing-diarization-") as temp:
            output_path = Path(temp) / "diarization.json"
            command = [str(self.helper_path), str(audio_path), str(output_path)]
            if speaker_count is not None:
                command.extend(("--num-speakers", str(speaker_count)))
            try:
                completed = self._runner(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                )
            except subprocess.TimeoutExpired as error:
                raise DiarizationError(
                    f"FluidAudio diarization timed out after {self.timeout_seconds:g} seconds"
                ) from error
            except subprocess.CalledProcessError as error:
                detail = (error.stderr or error.stdout or "helper failed").strip()
                raise DiarizationError(f"FluidAudio diarization failed: {detail}") from error
            except OSError as error:
                raise DiarizationError(
                    f"FluidAudio helper could not be started: {error}"
                ) from error

            if cancellation is not None and cancellation.is_cancelled():
                raise DiarizationError("Diarization was cancelled")
            if completed.returncode != 0:
                raise DiarizationError("FluidAudio diarization failed")
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise DiarizationError(
                    "FluidAudio helper did not produce valid JSON"
                ) from error
        return parse_diarization(payload, expected_duration_seconds=duration_seconds)


def parse_diarization(
    payload: object,
    *,
    expected_duration_seconds: float,
    boundary_tolerance_seconds: float = 0.01,
) -> Diarization:
    if not isinstance(payload, Mapping):
        raise DiarizationError("Diarization payload must be an object")
    if payload.get("schema_version") != 1:
        raise DiarizationError("Unsupported diarization schema version")
    duration = _finite_number(payload.get("duration_seconds"), "duration")
    processing = _finite_number(payload.get("processing_seconds"), "processing time")
    if duration <= 0 or processing < 0:
        raise DiarizationError("Diarization durations must be positive")
    if abs(duration - expected_duration_seconds) > max(
        boundary_tolerance_seconds, expected_duration_seconds * 1e-4
    ):
        raise DiarizationError("Diarization duration does not match the audio duration")

    speakers_value = payload.get("speakers")
    if not isinstance(speakers_value, Sequence) or isinstance(speakers_value, (str, bytes)):
        raise DiarizationError("Diarization speakers must be a list")
    speaker_ids = tuple(_identifier(value, "speaker") for value in speakers_value)
    if not speaker_ids:
        raise DiarizationError("Diarization found no speakers")
    if len(set(speaker_ids)) != len(speaker_ids):
        raise DiarizationError("Diarization speaker IDs must be unique")
    known = set(speaker_ids)

    segments_value = payload.get("segments")
    if not isinstance(segments_value, Sequence) or isinstance(segments_value, (str, bytes)):
        raise DiarizationError("Diarization segments must be a list")
    segments = []
    for index, item in enumerate(segments_value):
        if not isinstance(item, Mapping):
            raise DiarizationError(f"Diarization segment {index} must be an object")
        speaker_id = _identifier(item.get("speaker_id"), "segment speaker")
        if speaker_id not in known:
            raise DiarizationError(f"Diarization segment references unknown speaker {speaker_id}")
        start = _finite_number(item.get("start_seconds"), "segment start")
        end = _finite_number(item.get("end_seconds"), "segment end")
        if start < 0 or start > duration + boundary_tolerance_seconds:
            raise DiarizationError("Diarization segment start is outside audio bounds")
        if end <= start:
            raise DiarizationError("Diarization segment start must be before its end")
        if end > duration + boundary_tolerance_seconds:
            raise DiarizationError("Diarization segment end exceeds audio duration")
        segments.append(
            DiarizedSegment(
                speaker_id,
                min(max(start, 0.0), expected_duration_seconds),
                min(end, expected_duration_seconds),
            )
        )
    if not segments:
        raise DiarizationError("Diarization found no speech segments")
    segments.sort(key=lambda item: (item.start_seconds, item.end_seconds, item.speaker_id))

    return Diarization(
        duration_seconds=expected_duration_seconds,
        speaker_ids=tuple(sorted(speaker_ids)),
        segments=tuple(segments),
        engine=_identifier(payload.get("engine"), "engine"),
        engine_version=_identifier(payload.get("engine_version"), "engine version"),
        processing_seconds=processing,
    )


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DiarizationError(f"Diarization {label} must be a non-empty string")
    return value.strip()


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiarizationError(f"Diarization {label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise DiarizationError(f"Diarization {label} must be finite")
    return result
