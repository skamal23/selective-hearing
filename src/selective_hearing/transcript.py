from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .domain import TimeRange

TRANSCRIPT_SCHEMA_VERSION = 1
TRANSCRIPT_PIPELINE_VERSION = "4"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SENTENCE_END_PATTERN = re.compile(r"""[.!?]["')\]]*$""")


class TranscriptError(ValueError):
    pass


@dataclass(frozen=True)
class AsrWord:
    text: str
    start_seconds: float
    end_seconds: float
    confidence: float


@dataclass(frozen=True)
class AsrResult:
    engine: str
    engine_version: str
    model: str
    duration_seconds: float
    processing_seconds: float
    words: tuple[AsrWord, ...]


@dataclass(frozen=True)
class TranscriptWord:
    text: str
    start_seconds: float
    end_seconds: float
    confidence: float
    speaker_id: str | None


@dataclass(frozen=True)
class TranscriptCue:
    cue_id: str
    speaker_id: str | None
    start_seconds: float
    end_seconds: float
    text: str
    word_indices: tuple[int, ...]


@dataclass(frozen=True)
class TranscriptDocument:
    schema_version: int
    pipeline_version: str
    engine: str
    engine_version: str
    model: str
    source_audio_sha256: str
    source_audio_size: int
    source_audio_mtime_ns: int
    model_files_fingerprint: str
    speaker_activity_sha256: str
    duration_seconds: float
    processing_seconds: float
    words: tuple[TranscriptWord, ...]
    cues: tuple[TranscriptCue, ...]


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TranscriptError(f"Transcript {label} must be a non-empty string")
    return value.strip()


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise TranscriptError(f"Transcript {label} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TranscriptError(f"Transcript {label} must be a finite number") from error
    if not math.isfinite(number):
        raise TranscriptError(f"Transcript {label} must be finite")
    return number


def _validate_duration(value: object, expected: float) -> float:
    duration = _finite_number(value, "duration")
    if duration <= 0 or abs(duration - expected) > 0.12:
        raise TranscriptError("Transcript duration does not match the project")
    return duration


def parse_asr_output(payload: object, *, expected_duration_seconds: float) -> AsrResult:
    if not isinstance(payload, dict):
        raise TranscriptError("Transcript helper output must be an object")
    if payload.get("schema_version") != TRANSCRIPT_SCHEMA_VERSION:
        raise TranscriptError("Unsupported transcript helper schema")

    duration = _validate_duration(payload.get("duration_seconds"), expected_duration_seconds)
    processing_seconds = _finite_number(payload.get("processing_seconds"), "processing time")
    if processing_seconds < 0:
        raise TranscriptError("Transcript processing time must be non-negative")
    raw_tokens = payload.get("tokens")
    if not isinstance(raw_tokens, list):
        raise TranscriptError("Transcript tokens must be a list")

    words: list[AsrWord] = []
    previous_start = -1.0
    for index, raw in enumerate(raw_tokens):
        if not isinstance(raw, dict):
            raise TranscriptError(f"Transcript token {index} must be an object")
        text = _identifier(raw.get("text"), "token text")
        start = _finite_number(raw.get("start_seconds"), "token start")
        end = _finite_number(raw.get("end_seconds"), "token end")
        confidence = _finite_number(raw.get("confidence"), "token confidence")
        if start < 0 or start >= duration:
            raise TranscriptError("Transcript token start is outside audio bounds")
        if end <= start:
            raise TranscriptError("Transcript token start must be before its end")
        if end > duration + 0.02:
            raise TranscriptError("Transcript token end is outside audio bounds")
        if start < previous_start:
            raise TranscriptError("Transcript tokens must be ordered")
        if not 0 <= confidence <= 1:
            raise TranscriptError("Transcript token confidence must be between zero and one")
        words.append(AsrWord(text, start, min(end, duration), confidence))
        previous_start = start

    return AsrResult(
        engine=_identifier(payload.get("engine"), "engine"),
        engine_version=_identifier(payload.get("engine_version"), "engine version"),
        model=_identifier(payload.get("model"), "model"),
        duration_seconds=duration,
        processing_seconds=processing_seconds,
        words=tuple(words),
    )


def _range_overlap(start: float, end: float, ranges: Iterable[TimeRange]) -> float:
    return sum(
        max(0.0, min(end, item.end_seconds) - max(start, item.start_seconds))
        for item in ranges
    )


def speaker_activity_sha256(
    speaker_activity: Mapping[str, Sequence[TimeRange]],
) -> str:
    payload = [
        {
            "speaker_id": speaker_id,
            "ranges": [
                [item.start_seconds, item.end_seconds]
                for item in ranges
            ],
        }
        for speaker_id, ranges in sorted(speaker_activity.items())
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def attribute_words(
    words: Sequence[AsrWord],
    speaker_activity: Mapping[str, Sequence[TimeRange]],
    *,
    ambiguity_tolerance_seconds: float = 0.015,
    minimum_coverage_ratio: float = 0.5,
    minimum_winner_margin_ratio: float = 0.15,
) -> tuple[TranscriptWord, ...]:
    attributed = []
    for word in words:
        scores = sorted(
            (
                (_range_overlap(word.start_seconds, word.end_seconds, ranges), speaker_id)
                for speaker_id, ranges in speaker_activity.items()
            ),
            reverse=True,
        )
        speaker_id = None
        if scores and scores[0][0] > 0:
            runner_up = scores[1][0] if len(scores) > 1 else 0.0
            duration = word.end_seconds - word.start_seconds
            if (
                scores[0][0] / duration >= minimum_coverage_ratio
                and scores[0][0] - runner_up > ambiguity_tolerance_seconds
                and (scores[0][0] - runner_up) / duration
                >= minimum_winner_margin_ratio
            ):
                speaker_id = scores[0][1]
        attributed.append(
            TranscriptWord(
                word.text,
                word.start_seconds,
                word.end_seconds,
                word.confidence,
                speaker_id,
            )
        )
    return tuple(attributed)


def build_cues(
    words: Sequence[TranscriptWord],
    *,
    maximum_gap_seconds: float = 1.2,
    maximum_duration_seconds: float = 8.0,
    maximum_words: int = 28,
) -> tuple[TranscriptCue, ...]:
    cues: list[TranscriptCue] = []
    pending: list[tuple[int, TranscriptWord]] = []

    def flush() -> None:
        if not pending:
            return
        indices = tuple(index for index, _ in pending)
        items = [word for _, word in pending]
        cues.append(
            TranscriptCue(
                cue_id=f"cue-{len(cues) + 1:04d}",
                speaker_id=items[0].speaker_id,
                start_seconds=items[0].start_seconds,
                end_seconds=items[-1].end_seconds,
                text=" ".join(item.text for item in items),
                word_indices=indices,
            )
        )
        pending.clear()

    for index, word in enumerate(words):
        if pending:
            previous = pending[-1][1]
            first = pending[0][1]
            boundary = (
                word.speaker_id != previous.speaker_id
                or word.start_seconds - previous.end_seconds > maximum_gap_seconds
                or word.end_seconds - first.start_seconds > maximum_duration_seconds
                or len(pending) >= maximum_words
                or (
                    len(pending) >= 3
                    and _SENTENCE_END_PATTERN.search(previous.text) is not None
                )
            )
            if boundary:
                flush()
        pending.append((index, word))
    flush()
    return tuple(cues)


def create_transcript(
    result: AsrResult,
    speaker_activity: Mapping[str, Sequence[TimeRange]],
    *,
    source_audio_sha256: str,
    source_audio_size: int = 0,
    source_audio_mtime_ns: int = 0,
    model_files_fingerprint: str = "0" * 64,
) -> TranscriptDocument:
    if not _SHA256_PATTERN.fullmatch(source_audio_sha256):
        raise TranscriptError("Transcript source audio hash must be lowercase SHA-256")
    if source_audio_size < 0 or source_audio_mtime_ns < 0:
        raise TranscriptError("Transcript source audio identity is invalid")
    if not _SHA256_PATTERN.fullmatch(model_files_fingerprint):
        raise TranscriptError("Transcript model fingerprint must be lowercase SHA-256")
    words = attribute_words(result.words, speaker_activity)
    return TranscriptDocument(
        schema_version=TRANSCRIPT_SCHEMA_VERSION,
        pipeline_version=TRANSCRIPT_PIPELINE_VERSION,
        engine=result.engine,
        engine_version=result.engine_version,
        model=result.model,
        source_audio_sha256=source_audio_sha256,
        source_audio_size=source_audio_size,
        source_audio_mtime_ns=source_audio_mtime_ns,
        model_files_fingerprint=model_files_fingerprint,
        speaker_activity_sha256=speaker_activity_sha256(speaker_activity),
        duration_seconds=result.duration_seconds,
        processing_seconds=result.processing_seconds,
        words=words,
        cues=build_cues(words),
    )


def _document_payload(document: TranscriptDocument) -> dict:
    payload = asdict(document)
    payload["words"] = [asdict(word) for word in document.words]
    payload["cues"] = [
        {
            **asdict(cue),
            "word_indices": list(cue.word_indices),
        }
        for cue in document.cues
    ]
    return payload


def save_transcript(path: Path, document: TranscriptDocument) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}"
    try:
        temporary.write_text(
            json.dumps(_document_payload(document), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _parse_document_word(
    raw: object,
    *,
    duration_seconds: float,
    known_speaker_ids: set[str],
) -> TranscriptWord:
    if not isinstance(raw, dict):
        raise TranscriptError("Transcript words must be objects")
    text = _identifier(raw.get("text"), "word text")
    start = _finite_number(raw.get("start_seconds"), "word start")
    end = _finite_number(raw.get("end_seconds"), "word end")
    confidence = _finite_number(raw.get("confidence"), "word confidence")
    speaker = raw.get("speaker_id")
    if speaker is not None:
        speaker = _identifier(speaker, "word speaker")
        if speaker not in known_speaker_ids:
            raise TranscriptError(f"Transcript word references unknown speaker {speaker}")
    if (
        start < 0
        or start >= duration_seconds
        or end <= start
        or end > duration_seconds + 0.02
        or min(end, duration_seconds) <= start
    ):
        raise TranscriptError("Transcript word timing is outside project bounds")
    if not 0 <= confidence <= 1:
        raise TranscriptError("Transcript word confidence must be between zero and one")
    return TranscriptWord(text, start, min(end, duration_seconds), confidence, speaker)


def _parse_document_cue(
    raw: object,
    *,
    words: tuple[TranscriptWord, ...],
    duration_seconds: float,
    known_speaker_ids: set[str],
) -> TranscriptCue:
    if not isinstance(raw, dict):
        raise TranscriptError("Transcript cues must be objects")
    cue_id = _identifier(raw.get("cue_id"), "cue ID")
    speaker = raw.get("speaker_id")
    if speaker is not None:
        speaker = _identifier(speaker, "cue speaker")
        if speaker not in known_speaker_ids:
            raise TranscriptError(f"Transcript cue references unknown speaker {speaker}")
    start = _finite_number(raw.get("start_seconds"), "cue start")
    end = _finite_number(raw.get("end_seconds"), "cue end")
    text = _identifier(raw.get("text"), "cue text")
    raw_indices = raw.get("word_indices")
    if not isinstance(raw_indices, list) or not raw_indices:
        raise TranscriptError("Transcript cue word indices must be a non-empty list")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_indices):
        raise TranscriptError("Transcript cue word indices must be integers")
    indices = tuple(raw_indices)
    if indices != tuple(range(indices[0], indices[-1] + 1)):
        raise TranscriptError("Transcript cue word indices must be contiguous")
    if indices[0] < 0 or indices[-1] >= len(words):
        raise TranscriptError("Transcript cue references a missing word")
    referenced = words[indices[0] : indices[-1] + 1]
    if (
        start < 0
        or end <= start
        or end > duration_seconds + 0.02
        or abs(start - referenced[0].start_seconds) > 0.001
        or abs(end - referenced[-1].end_seconds) > 0.001
        or any(word.speaker_id != speaker for word in referenced)
        or text != " ".join(word.text for word in referenced)
    ):
        raise TranscriptError("Transcript cue does not match its words")
    return TranscriptCue(cue_id, speaker, start, min(end, duration_seconds), text, indices)


def load_transcript(
    path: Path,
    *,
    expected_source_audio_sha256: str | None,
    expected_speaker_activity_sha256: str,
    expected_duration_seconds: float,
    known_speaker_ids: set[str],
    expected_source_audio_size: int | None = None,
    expected_source_audio_mtime_ns: int | None = None,
    expected_model_files_fingerprint: str | None = None,
) -> TranscriptDocument:
    try:
        payload = json.loads(path.expanduser().resolve().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TranscriptError("Transcript cache could not be read") from error
    if not isinstance(payload, dict) or payload.get("schema_version") != TRANSCRIPT_SCHEMA_VERSION:
        raise TranscriptError("Unsupported transcript cache schema")
    if payload.get("pipeline_version") != TRANSCRIPT_PIPELINE_VERSION:
        raise TranscriptError("Transcript cache was created by a different pipeline")
    source_hash = payload.get("source_audio_sha256")
    if not isinstance(source_hash, str) or not _SHA256_PATTERN.fullmatch(source_hash):
        raise TranscriptError("Transcript source audio hash is invalid")
    if (
        expected_source_audio_sha256 is not None
        and source_hash != expected_source_audio_sha256
    ):
        raise TranscriptError("Transcript source audio has changed")
    source_size = payload.get("source_audio_size")
    source_mtime_ns = payload.get("source_audio_mtime_ns")
    if (
        isinstance(source_size, bool)
        or not isinstance(source_size, int)
        or source_size < 0
        or isinstance(source_mtime_ns, bool)
        or not isinstance(source_mtime_ns, int)
        or source_mtime_ns < 0
    ):
        raise TranscriptError("Transcript source audio identity is invalid")
    if (
        expected_source_audio_size is not None
        and source_size != expected_source_audio_size
    ) or (
        expected_source_audio_mtime_ns is not None
        and source_mtime_ns != expected_source_audio_mtime_ns
    ):
        raise TranscriptError("Transcript source audio has changed")
    model_fingerprint = payload.get("model_files_fingerprint")
    if (
        not isinstance(model_fingerprint, str)
        or not _SHA256_PATTERN.fullmatch(model_fingerprint)
    ):
        raise TranscriptError("Transcript model fingerprint is invalid")
    if (
        expected_model_files_fingerprint is not None
        and model_fingerprint != expected_model_files_fingerprint
    ):
        raise TranscriptError("Transcript model files have changed")
    activity_hash = payload.get("speaker_activity_sha256")
    if activity_hash != expected_speaker_activity_sha256:
        raise TranscriptError("Transcript speaker activity has changed")
    duration = _validate_duration(payload.get("duration_seconds"), expected_duration_seconds)
    raw_words = payload.get("words")
    if not isinstance(raw_words, list):
        raise TranscriptError("Transcript words must be a list")
    words = tuple(
        _parse_document_word(
            raw,
            duration_seconds=duration,
            known_speaker_ids=known_speaker_ids,
        )
        for raw in raw_words
    )
    if any(current.start_seconds < previous.start_seconds for previous, current in zip(words, words[1:])):
        raise TranscriptError("Transcript words must be ordered")
    raw_cues = payload.get("cues")
    if not isinstance(raw_cues, list):
        raise TranscriptError("Transcript cues must be a list")
    cues = tuple(
        _parse_document_cue(
            raw,
            words=words,
            duration_seconds=duration,
            known_speaker_ids=known_speaker_ids,
        )
        for raw in raw_cues
    )
    if len({cue.cue_id for cue in cues}) != len(cues):
        raise TranscriptError("Transcript cue IDs must be unique")

    processing_seconds = _finite_number(payload.get("processing_seconds"), "processing time")
    if processing_seconds < 0:
        raise TranscriptError("Transcript processing time must be non-negative")
    return TranscriptDocument(
        schema_version=TRANSCRIPT_SCHEMA_VERSION,
        pipeline_version=TRANSCRIPT_PIPELINE_VERSION,
        engine=_identifier(payload.get("engine"), "engine"),
        engine_version=_identifier(payload.get("engine_version"), "engine version"),
        model=_identifier(payload.get("model"), "model"),
        source_audio_sha256=source_hash,
        source_audio_size=source_size,
        source_audio_mtime_ns=source_mtime_ns,
        model_files_fingerprint=model_fingerprint,
        speaker_activity_sha256=activity_hash,
        duration_seconds=duration,
        processing_seconds=processing_seconds,
        words=words,
        cues=cues,
    )


def transcript_payload(document: TranscriptDocument) -> dict:
    return _document_payload(document)
