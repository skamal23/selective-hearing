from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from selective_hearing.diarization import (
    DiarizationError,
    FluidAudioDiarizer,
    parse_diarization,
)


def _payload() -> dict:
    return {
        "schema_version": 1,
        "engine": "FluidAudio",
        "engine_version": "0.12.6",
        "duration_seconds": 4.0,
        "processing_seconds": 0.2,
        "speakers": ["S1", "S2"],
        "segments": [
            {"speaker_id": "S1", "start_seconds": 0.0, "end_seconds": 2.2},
            {"speaker_id": "S2", "start_seconds": 1.8, "end_seconds": 4.0},
        ],
    }


def test_parse_diarization_preserves_overlap_and_orders_segments() -> None:
    payload = _payload()
    payload["segments"].reverse()

    result = parse_diarization(payload, expected_duration_seconds=4.0)

    assert result.speaker_ids == ("S1", "S2")
    assert [segment.speaker_id for segment in result.segments] == ["S1", "S2"]
    assert result.segments[0].end_seconds > result.segments[1].start_seconds


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value.update(schema_version=2), "schema"),
        (lambda value: value.update(duration_seconds=float("nan")), "finite"),
        (lambda value: value.update(speakers=["S1", "S1"]), "unique"),
        (lambda value: value["segments"][0].update(speaker_id="S3"), "unknown"),
        (lambda value: value["segments"][0].update(start_seconds=-0.1), "bounds"),
        (lambda value: value["segments"][0].update(end_seconds=0.0), "before"),
        (lambda value: value["segments"][1].update(end_seconds=4.5), "duration"),
    ],
)
def test_parse_diarization_rejects_invalid_payload(mutate, message: str) -> None:
    payload = _payload()
    mutate(payload)

    with pytest.raises(DiarizationError, match=message):
        parse_diarization(payload, expected_duration_seconds=4.0)


def test_parse_diarization_tolerates_tiny_duration_rounding() -> None:
    payload = _payload()
    payload["segments"][1]["end_seconds"] = 4.0005

    result = parse_diarization(payload, expected_duration_seconds=4.0)

    assert result.segments[-1].end_seconds == 4.0


def test_fluid_audio_runner_reads_valid_atomic_output(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.touch()
    helper = tmp_path / "helper"
    helper.touch()

    def run(command, **kwargs):
        Path(command[-1]).write_text(json.dumps(_payload()), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    result = FluidAudioDiarizer(helper, runner=run).diarize(audio, 4.0)

    assert result.engine_version == "0.12.6"
    assert len(result.segments) == 2


def test_fluid_audio_runner_can_request_exact_speaker_count(tmp_path: Path) -> None:
    audio = tmp_path / "audio.wav"
    audio.touch()
    helper = tmp_path / "helper"
    helper.touch()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        Path(command[2]).write_text(json.dumps(_payload()), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    FluidAudioDiarizer(helper, runner=run).diarize(audio, 4.0, speaker_count=3)

    assert commands == [
        [str(helper.resolve()), str(audio.resolve()), commands[0][2], "--num-speakers", "3"]
    ]


def test_fluid_audio_runner_reports_process_failure(tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    audio = tmp_path / "audio.wav"
    helper.touch()
    audio.touch()

    def run(*args, **kwargs):
        raise subprocess.CalledProcessError(2, args[0], stderr="model failed")

    with pytest.raises(DiarizationError, match="model failed"):
        FluidAudioDiarizer(helper, runner=run).diarize(audio, 4.0)


def test_fluid_audio_runner_reports_timeout(tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    audio = tmp_path / "audio.wav"
    helper.touch()
    audio.touch()

    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 10)

    with pytest.raises(DiarizationError, match="timed out"):
        FluidAudioDiarizer(helper, runner=run, timeout_seconds=10).diarize(audio, 4.0)


def test_fluid_audio_runner_honors_pre_cancelled_token(tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    audio = tmp_path / "audio.wav"
    helper.touch()
    audio.touch()

    class Cancelled:
        def is_cancelled(self) -> bool:
            return True

    with pytest.raises(DiarizationError, match="cancelled"):
        FluidAudioDiarizer(helper).diarize(audio, 4.0, cancellation=Cancelled())
