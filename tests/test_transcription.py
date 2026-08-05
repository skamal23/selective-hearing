from __future__ import annotations

import json
from pathlib import Path

import pytest

from selective_hearing.transcription import (
    FluidAudioTranscriber,
    TranscriptionError,
    transcriber_helper_candidates,
)


def _helper_payload() -> dict:
    return {
        "schema_version": 1,
        "engine": "FluidAudio",
        "engine_version": "revision",
        "model": "parakeet-tdt-0.6b-v3-coreml",
        "duration_seconds": 4.0,
        "processing_seconds": 0.2,
        "tokens": [
            {
                "text": "Hello",
                "start_seconds": 0.1,
                "end_seconds": 0.5,
                "confidence": 0.95,
            }
        ],
    }


def test_transcriber_runs_native_helper_and_parses_result(tmp_path: Path) -> None:
    helper = tmp_path / "selective-hearing-transcriber"
    payload = json.dumps(_helper_payload())
    helper.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "import json",
                "import pathlib",
                "import sys",
                "print(json.dumps({'type': 'progress', 'value': 0.4, "
                "'message': 'Transcribing locally'}), flush=True)",
                f"pathlib.Path(sys.argv[2]).write_text({payload!r}, encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )
    helper.chmod(0o755)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")
    progress = []

    result = FluidAudioTranscriber(
        helper,
        progress=lambda value, message: progress.append((value, message)),
    ).transcribe(audio, 4.0)

    assert result.words[0].text == "Hello"
    assert progress == [(0.4, "Transcribing locally")]


def test_transcriber_surfaces_helper_errors(tmp_path: Path) -> None:
    helper = tmp_path / "selective-hearing-transcriber"
    helper.write_text(
        "#!/bin/sh\necho 'model download failed' >&2\nexit 1\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture")

    with pytest.raises(TranscriptionError, match="model download failed"):
        FluidAudioTranscriber(helper).transcribe(audio, 4.0)


def test_transcriber_helper_candidates_prefer_bundled_resource(tmp_path: Path) -> None:
    executable = Path("/Applications/Selective Hearing.app/Contents/MacOS/selective-hearing")

    candidates = transcriber_helper_candidates(executable, tmp_path)

    assert candidates[0] == Path(
        "/Applications/Selective Hearing.app/Contents/Resources/bin/"
        "selective-hearing-transcriber"
    )
    assert candidates[1] == (
        tmp_path
        / "native/diarizer/.build/release/selective-hearing-transcriber"
    )
