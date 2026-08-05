from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Mapping

from .transcript import TranscriptCue, TranscriptDocument, TranscriptWord


class TranscriptExportError(ValueError):
    pass


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _webvtt_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _label(speaker_id: str | None, labels: Mapping[str, str]) -> str:
    if speaker_id is None:
        return "Unknown speaker"
    value = labels.get(speaker_id, "").strip()
    return value or speaker_id


def _selected(
    document: TranscriptDocument,
    speaker_id: str | None,
    known_speaker_ids: set[str],
) -> tuple[tuple[TranscriptWord, ...], tuple[TranscriptCue, ...]]:
    if speaker_id is None:
        return document.words, document.cues
    if speaker_id not in known_speaker_ids:
        raise TranscriptExportError(f"Transcript does not contain speaker {speaker_id}")
    return (
        tuple(word for word in document.words if word.speaker_id == speaker_id),
        tuple(cue for cue in document.cues if cue.speaker_id == speaker_id),
    )


def _json_payload(
    document: TranscriptDocument,
    words: tuple[TranscriptWord, ...],
    cues: tuple[TranscriptCue, ...],
    labels: Mapping[str, str],
) -> dict:
    selected_word_ids = {id(word) for word in words}
    selected_original_indices = [
        index
        for index, word in enumerate(document.words)
        if id(word) in selected_word_ids
    ]
    remapped_indices = {
        original: filtered
        for filtered, original in enumerate(selected_original_indices)
    }
    return {
        "schema_version": document.schema_version,
        "pipeline_version": document.pipeline_version,
        "engine": document.engine,
        "engine_version": document.engine_version,
        "model": document.model,
        "source_audio_sha256": document.source_audio_sha256,
        "source_audio_size": document.source_audio_size,
        "source_audio_mtime_ns": document.source_audio_mtime_ns,
        "model_files_fingerprint": document.model_files_fingerprint,
        "speaker_activity_sha256": document.speaker_activity_sha256,
        "duration_seconds": document.duration_seconds,
        "processing_seconds": document.processing_seconds,
        "speaker_labels": dict(sorted(labels.items())),
        "words": [asdict(word) for word in words],
        "cues": [
            {
                **asdict(cue),
                "word_indices": [
                    remapped_indices[index]
                    for index in cue.word_indices
                    if index in remapped_indices
                ],
            }
            for cue in cues
        ],
    }


def render_transcript(
    document: TranscriptDocument,
    format_name: str,
    *,
    labels: Mapping[str, str],
    speaker_id: str | None = None,
) -> str:
    if not isinstance(format_name, str) or format_name.lower() not in {"txt", "vtt", "json"}:
        raise TranscriptExportError("Unsupported transcript export format")
    if not math.isfinite(document.duration_seconds) or document.duration_seconds <= 0:
        raise TranscriptExportError("Transcript duration is invalid")
    words, cues = _selected(document, speaker_id, set(labels))
    format_name = format_name.lower()

    if format_name == "json":
        return json.dumps(
            _json_payload(document, words, cues, labels),
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    if format_name == "txt":
        return "".join(
            f"[{_clock(cue.start_seconds)}] {_label(cue.speaker_id, labels)}: {cue.text}\n\n"
            for cue in cues
        ).rstrip() + "\n"

    blocks = ["WEBVTT", ""]
    for cue in cues:
        blocks.extend(
            [
                f"{_webvtt_time(cue.start_seconds)} --> {_webvtt_time(cue.end_seconds)}",
                f"{_label(cue.speaker_id, labels)}: {cue.text}",
                "",
            ]
        )
    return "\n".join(blocks)
