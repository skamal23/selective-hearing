from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from selective_hearing.domain import (
    AudioTrack,
    PreparedProject,
    ProcessingMetadata,
    SpeakerTrack,
    TimeRange,
)
from selective_hearing.transcript import parse_asr_output
from selective_hearing.transcript_service import (
    generate_project_transcript,
    load_project_transcript,
    transcript_status_payload,
)
from selective_hearing.transcription import FLUID_AUDIO_REVISION, PARAKEET_MODEL


def _project(tmp_path: Path) -> PreparedProject:
    audio = tmp_path / "audio" / "original.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"aligned audio")
    return PreparedProject(
        root=tmp_path,
        source_video=tmp_path / "source.mp4",
        duration_seconds=4.0,
        speakers=(
            SpeakerTrack(
                "person-a",
                (),
                tmp_path / "mouth.mp4",
                activity=(TimeRange(0.0, 2.0),),
                voice_status="ready",
            ),
        ),
        audio_tracks=(AudioTrack("original", "Original", audio),),
        processing=ProcessingMetadata(
            "3",
            "2026-07-30T00:00:00Z",
            artifact_hashes=(
                (
                    "audio/original.wav",
                    "8c6bda372339b543acc70e565219faf28464844349641b27bc3d86eccb798948",
                ),
            ),
        ),
        version=3,
    )


class _Transcriber:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, path: Path, duration_seconds: float):
        self.calls += 1
        assert path.name == "original.wav"
        return parse_asr_output(
            {
                "schema_version": 1,
                "engine": "FluidAudio",
                "engine_version": FLUID_AUDIO_REVISION,
                "model": PARAKEET_MODEL,
                "duration_seconds": duration_seconds,
                "processing_seconds": 0.25,
                "tokens": [
                    {
                        "text": "Hello.",
                        "start_seconds": 0.2,
                        "end_seconds": 0.8,
                        "confidence": 0.95,
                    }
                ],
            },
            expected_duration_seconds=duration_seconds,
        )


def test_generate_project_transcript_is_cached_and_speaker_linked(tmp_path: Path) -> None:
    project = _project(tmp_path)
    transcriber = _Transcriber()

    first = generate_project_transcript(project, transcriber)
    second = generate_project_transcript(project, transcriber)

    assert transcriber.calls == 1
    assert first == second
    assert first.words[0].speaker_id == "person-a"
    assert (tmp_path / "transcript.json").is_file()


def test_invalid_transcript_cache_is_reported_as_missing(tmp_path: Path) -> None:
    project = _project(tmp_path)
    (tmp_path / "transcript.json").write_text("{broken", encoding="utf-8")

    assert load_project_transcript(project) is None
    assert transcript_status_payload(project) == {"status": "missing"}


def test_changed_speaker_activity_invalidates_cached_attribution(tmp_path: Path) -> None:
    project = _project(tmp_path)
    transcriber = _Transcriber()
    generate_project_transcript(project, transcriber)
    changed_speaker = replace(
        project.speakers[0],
        activity=(TimeRange(2.0, 3.0),),
    )
    changed_project = replace(project, speakers=(changed_speaker,))

    regenerated = generate_project_transcript(changed_project, transcriber)

    assert transcriber.calls == 2
    assert regenerated.words[0].speaker_id is None


def test_changed_audio_bytes_invalidate_cached_transcript(tmp_path: Path) -> None:
    project = _project(tmp_path)
    generate_project_transcript(project, _Transcriber())

    project.audio_tracks[0].path.write_bytes(b"different aligned audio")

    assert load_project_transcript(project) is None


def test_changed_transcription_engine_invalidates_cached_transcript(tmp_path: Path) -> None:
    project = _project(tmp_path)
    generate_project_transcript(project, _Transcriber())
    path = tmp_path / "transcript.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["engine_version"] = "different-revision"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_project_transcript(project) is None


def test_changed_model_files_invalidate_cached_transcript(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = _project(tmp_path)
    monkeypatch.setattr(
        "selective_hearing.transcript_service.model_files_fingerprint",
        lambda: "1" * 64,
    )
    generate_project_transcript(project, _Transcriber())
    monkeypatch.setattr(
        "selective_hearing.transcript_service.model_files_fingerprint",
        lambda: "2" * 64,
    )

    assert load_project_transcript(project) is None


def test_ready_transcript_status_contains_document(tmp_path: Path) -> None:
    project = _project(tmp_path)
    generate_project_transcript(project, _Transcriber())

    payload = transcript_status_payload(project)

    assert payload["status"] == "ready"
    assert payload["document"]["cues"][0]["speakerId"] == "person-a"
