from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .assets import sha256_file
from .domain import AudioTrack, PreparedProject
from .transcript import (
    AsrResult,
    TranscriptDocument,
    TranscriptError,
    create_transcript,
    load_transcript,
    save_transcript,
    speaker_activity_sha256,
)
from .transcription import (
    FLUID_AUDIO_REVISION,
    PARAKEET_MODEL,
    model_files_fingerprint,
)

TRANSCRIPT_FILENAME = "transcript.json"


class Transcriber(Protocol):
    def transcribe(self, audio_path: Path, duration_seconds: float) -> AsrResult:
        ...


def original_audio_track(project: PreparedProject) -> AudioTrack:
    track = next(
        (item for item in project.audio_tracks if item.speaker_id is None),
        None,
    )
    if track is None:
        raise TranscriptError("Project does not contain its original aligned audio")
    return track


def source_audio_sha256(project: PreparedProject, track: AudioTrack | None = None) -> str:
    track = track or original_audio_track(project)
    try:
        track.path.resolve().relative_to(project.root.resolve())
    except ValueError as error:
        raise TranscriptError("Transcript audio must be inside the project folder") from error
    return sha256_file(track.path)


def source_audio_identity(
    project: PreparedProject,
    track: AudioTrack | None = None,
) -> tuple[int, int]:
    track = track or original_audio_track(project)
    try:
        track.path.resolve().relative_to(project.root.resolve())
    except ValueError as error:
        raise TranscriptError("Transcript audio must be inside the project folder") from error
    stat = track.path.stat()
    return stat.st_size, stat.st_mtime_ns


def load_project_transcript(project: PreparedProject) -> TranscriptDocument | None:
    path = project.root / TRANSCRIPT_FILENAME
    if not path.is_file():
        return None
    track = original_audio_track(project)
    known_speaker_ids = {
        speaker.speaker_id
        for speaker in project.speakers
        if speaker.voice_status in {"ready", "legacy"}
    }
    activity = {
        speaker.speaker_id: speaker.activity
        for speaker in project.speakers
        if speaker.voice_status in {"ready", "legacy"} and speaker.activity
    }
    source_size, source_mtime_ns = source_audio_identity(project, track)
    try:
        document = load_transcript(
            path,
            expected_source_audio_sha256=None,
            expected_source_audio_size=source_size,
            expected_source_audio_mtime_ns=source_mtime_ns,
            expected_model_files_fingerprint=model_files_fingerprint(),
            expected_speaker_activity_sha256=speaker_activity_sha256(activity),
            expected_duration_seconds=project.duration_seconds,
            known_speaker_ids=known_speaker_ids,
        )
        if (
            document.engine != "FluidAudio"
            or document.engine_version != FLUID_AUDIO_REVISION
            or document.model != PARAKEET_MODEL
        ):
            return None
        return document
    except TranscriptError:
        return None


def generate_project_transcript(
    project: PreparedProject,
    transcriber: Transcriber,
) -> TranscriptDocument:
    cached = load_project_transcript(project)
    if cached is not None:
        return cached
    track = original_audio_track(project)
    result = transcriber.transcribe(track.path, project.duration_seconds)
    activity = {
        speaker.speaker_id: speaker.activity
        for speaker in project.speakers
        if speaker.voice_status in {"ready", "legacy"} and speaker.activity
    }
    source_size, source_mtime_ns = source_audio_identity(project, track)
    document = create_transcript(
        result,
        activity,
        source_audio_sha256=source_audio_sha256(project, track),
        source_audio_size=source_size,
        source_audio_mtime_ns=source_mtime_ns,
        model_files_fingerprint=model_files_fingerprint(),
    )
    save_transcript(project.root / TRANSCRIPT_FILENAME, document)
    return document


def transcript_document_payload(document: TranscriptDocument) -> dict:
    return {
        "schemaVersion": document.schema_version,
        "engine": document.engine,
        "engineVersion": document.engine_version,
        "model": document.model,
        "durationSeconds": document.duration_seconds,
        "processingSeconds": document.processing_seconds,
        "words": [
            {
                "text": word.text,
                "startSeconds": word.start_seconds,
                "endSeconds": word.end_seconds,
                "confidence": word.confidence,
                "speakerId": word.speaker_id,
            }
            for word in document.words
        ],
        "cues": [
            {
                "cueId": cue.cue_id,
                "speakerId": cue.speaker_id,
                "startSeconds": cue.start_seconds,
                "endSeconds": cue.end_seconds,
                "text": cue.text,
                "wordIndices": list(cue.word_indices),
            }
            for cue in document.cues
        ],
    }


def transcript_status_payload(project: PreparedProject) -> dict:
    document = load_project_transcript(project)
    if document is None:
        return {"status": "missing"}
    return {
        "status": "ready",
        "document": transcript_document_payload(document),
    }
