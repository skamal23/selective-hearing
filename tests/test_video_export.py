import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.domain import TimeRange
from selective_hearing.media import probe_video
from selective_hearing.video_export import (
    build_speaking_filter,
    mp4_export_arguments,
    prepare_speaking_ranges,
)


def test_prepare_speaking_ranges_pads_clamps_and_merges_short_gaps() -> None:
    ranges = prepare_speaking_ranges(
        (
            TimeRange(0.05, 0.40),
            TimeRange(0.65, 1.00),
            TimeRange(2.0, 2.3),
        ),
        duration_seconds=2.2,
    )

    assert ranges == (
        TimeRange(0.0, 1.2),
        TimeRange(1.8, 2.2),
    )


def test_prepare_speaking_ranges_rejects_empty_or_tiny_activity() -> None:
    assert prepare_speaking_ranges((), duration_seconds=10.0) == ()
    assert prepare_speaking_ranges(
        (TimeRange(1.0, 1.03),),
        duration_seconds=10.0,
        padding_seconds=0.0,
    ) == ()


def test_prepare_speaking_ranges_orders_external_activity_input() -> None:
    ranges = prepare_speaking_ranges(
        (TimeRange(5.0, 6.0), TimeRange(1.0, 2.0)),
        duration_seconds=10.0,
        padding_seconds=0.0,
    )

    assert ranges == (TimeRange(1.0, 2.0), TimeRange(5.0, 6.0))


@pytest.mark.parametrize("duration", [0.0, -1.0, float("nan")])
def test_prepare_speaking_ranges_requires_valid_duration(duration: float) -> None:
    with pytest.raises(ValueError, match="duration"):
        prepare_speaking_ranges((TimeRange(0.0, 1.0),), duration_seconds=duration)


def test_speaking_filter_trims_original_video_and_isolated_audio() -> None:
    script = build_speaking_filter(
        (TimeRange(0.0, 1.2), TimeRange(2.0, 3.5)),
    )

    assert "[0:v]trim=start=0:end=1.2,setpts=PTS-STARTPTS[v0]" in script
    assert "[1:a]atrim=start=2:end=3.5,asetpts=PTS-STARTPTS" in script
    assert "[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]" in script


def test_mp4_export_arguments_preserve_full_frame_and_use_filter_script(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source clip.mp4"
    audio = tmp_path / "Person 1.wav"
    script = tmp_path / "speaking.ffscript"
    destination = tmp_path / "Person 1 - Speaking Clips.mp4"

    arguments = mp4_export_arguments(source, audio, script, destination)

    assert arguments[:6] == (
        "-y",
        "-v",
        "error",
        "-i",
        str(source.resolve()),
        "-i",
    )
    assert str(audio.resolve()) in arguments
    assert ("-filter_complex_script", str(script.resolve())) == (
        arguments[arguments.index("-filter_complex_script")],
        arguments[arguments.index("-filter_complex_script") + 1],
    )
    assert "crop" not in " ".join(arguments)
    assert "scale" not in " ".join(arguments)
    assert arguments[-1] == str(destination.resolve())


def test_mp4_export_produces_playable_full_frame_speaking_clips(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    isolated_audio = tmp_path / "isolated.wav"
    samples = np.arange(48_000, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440 * samples / 48_000)
    sf.write(isolated_audio, np.column_stack((tone, tone)), 48_000)
    script = tmp_path / "speaking.ffscript"
    script.write_text(
        build_speaking_filter((TimeRange(0.1, 0.3), TimeRange(0.6, 0.8))),
        encoding="utf-8",
    )
    destination = tmp_path / "speaking.mp4"

    subprocess.run(
        ("ffmpeg",) + mp4_export_arguments(
            sample_video,
            isolated_audio,
            script,
            destination,
        ),
        check=True,
        capture_output=True,
        text=True,
    )

    exported = probe_video(destination)
    source = probe_video(sample_video)
    assert (exported.width, exported.height) == (source.width, source.height)
    assert exported.duration_seconds == pytest.approx(0.4, abs=0.08)
