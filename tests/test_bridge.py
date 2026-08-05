import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import selective_hearing.bridge as bridge
from selective_hearing.bridge import project_payload
from selective_hearing.domain import (
    AudioTrack,
    FaceBox,
    FaceObservation,
    PreparedProject,
    SpeakerTrack,
    TimeRange,
    VideoInfo,
)


def test_recent_command_does_not_import_processing_pipeline(tmp_path: Path) -> None:
    script = """
import sys
sys.modules['selective_hearing.pipeline'] = None
from selective_hearing.bridge import main
raise SystemExit(main(['recent', sys.argv[1]]))
"""

    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"type": "complete", "projects": []}


def test_project_payload_exposes_only_ready_voices_in_stable_compact_shape(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mp4"
    original = tmp_path / "original.wav"
    focus = tmp_path / "focus.wav"
    ready_thumbnail = tmp_path / "ready.jpg"
    unavailable_thumbnail = tmp_path / "unavailable.jpg"
    manifest = tmp_path / "manifest.json"
    project = PreparedProject(
        root=tmp_path,
        source_video=source,
        duration_seconds=12.5,
        speakers=(
            SpeakerTrack(
                "person-ready",
                (
                    FaceObservation(
                        1.00004,
                        FaceBox(0.123456789, 0.234567891, 0.345678912, 0.456789123),
                    ),
                    FaceObservation(1.04, FaceBox(0.11, 0.2, 0.3, 0.4)),
                ),
                tmp_path / "ready-mouth.mp4",
                activity=(TimeRange(0.75, 2.25),),
                thumbnail_path=ready_thumbnail,
                voice_status="ready",
            ),
            SpeakerTrack(
                "person-unavailable",
                (FaceObservation(2.0, FaceBox(0.5, 0.2, 0.2, 0.3)),),
                tmp_path / "unavailable-mouth.mp4",
                thumbnail_path=unavailable_thumbnail,
                voice_status="unavailable",
            ),
        ),
        audio_tracks=(
            AudioTrack("original", "Original", original),
            AudioTrack("focus-ready", "Old label", focus, "person-ready"),
        ),
        version=3,
    )
    video = VideoInfo(source, 1920, 1080, 25.0, 0.0, 0.0, 12.5, True)

    payload = project_payload(project, manifest_path=manifest, video=video)

    assert payload["sourceVideoPath"] == str(source.resolve())
    assert payload["manifestPath"] == str(manifest.resolve())
    assert payload["video"] == {
        "width": 1920,
        "height": 1080,
        "frameRate": 25.0,
        "durationSeconds": 12.5,
    }
    assert payload["tracks"] == [
        {
            "trackId": "original",
            "label": "Original",
            "speakerId": None,
            "path": str(original.resolve()),
        },
        {
            "trackId": "focus-ready",
            "label": "Person 1",
            "speakerId": "person-ready",
            "path": str(focus.resolve()),
        },
    ]
    assert payload["speakers"] == [
        {
            "speakerId": "person-ready",
            "label": "Person 1",
            "trackId": "focus-ready",
            "thumbnailPath": str(ready_thumbnail.resolve()),
            "activity": [[0.75, 2.25]],
            "observations": [
                [1.0, 0.1235, 0.2346, 0.3457, 0.4568],
                [1.04, 0.11, 0.2, 0.3, 0.4],
            ],
        }
    ]


def test_load_payload_reuses_video_probe_from_quick_validation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = object()
    video = object()
    validate = Mock(return_value=video)
    payload = Mock(return_value={"loaded": True})
    monkeypatch.setattr(bridge, "load_project", Mock(return_value=project))
    monkeypatch.setattr(bridge, "validate_project_media_quick", validate)
    monkeypatch.setattr(bridge, "project_payload", payload)

    result = bridge._load_payload(tmp_path / "manifest.json")

    assert result == {"loaded": True}
    validate.assert_called_once_with(project)
    payload.assert_called_once_with(
        project,
        manifest_path=tmp_path / "manifest.json",
        video=video,
    )


def test_transcribe_project_reports_non_blocking_progress_and_returns_document(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = object()
    document = object()
    payload = {"schemaVersion": 1, "cues": []}
    transcriber = object()
    monkeypatch.setattr(bridge, "load_project", Mock(return_value=project))
    monkeypatch.setattr(bridge, "validate_project_media_quick", Mock())
    monkeypatch.setattr(
        bridge,
        "FluidAudioTranscriber",
        Mock(
            side_effect=lambda helper_path, progress: (
                progress(1.0, "Native helper finished"),
                transcriber,
            )[1]
        ),
    )
    generate = Mock(return_value=document)
    monkeypatch.setattr(bridge, "generate_project_transcript", generate)
    monkeypatch.setattr(bridge, "transcript_document_payload", Mock(return_value=payload))
    progress = Mock()
    helper = tmp_path / "selective-hearing-transcriber"

    result = bridge._transcribe_project(
        tmp_path / "manifest.json",
        helper,
        progress=progress,
    )

    assert result == payload
    generate.assert_called_once_with(project, transcriber)
    assert progress.call_args_list == [
        ((0.02, "Preparing the private transcription model"),),
        ((0.94, "Finalizing local transcription"),),
        ((0.96, "Linking words to speakers"),),
        ((1.0, "Transcript ready"),),
    ]


def test_project_payload_includes_transcript_state(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.mp4"
    original = tmp_path / "original.wav"
    project = PreparedProject(
        root=tmp_path,
        source_video=source,
        duration_seconds=2.0,
        audio_tracks=(AudioTrack("original", "Original", original),),
        version=3,
    )
    video = VideoInfo(source, 640, 360, 25.0, 0.0, 0.0, 2.0, True)
    status = {"status": "ready", "document": {"cues": []}}
    monkeypatch.setattr(bridge, "transcript_status_payload", Mock(return_value=status))

    payload = project_payload(project, manifest_path=tmp_path / "manifest.json", video=video)

    assert payload["transcript"] == status
