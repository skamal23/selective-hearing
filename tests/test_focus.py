from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import selective_hearing.enrollment as enrollment_module
import selective_hearing.focus as focus_module
from selective_hearing.domain import TimeRange
from selective_hearing.focus import detect_target_activity, merge_activity_ranges, render_focus


def test_render_focus_is_exact_original_when_target_has_no_activity(tmp_path: Path) -> None:
    original_path, target_path, original = _write_tracks(tmp_path)
    output = tmp_path / "focus.wav"

    render_focus(original_path, target_path, (), output)
    rendered, sample_rate = sf.read(output, dtype="float32", always_2d=True)

    assert sample_rate == 48_000
    assert np.array_equal(rendered, original)


def test_render_focus_uses_target_during_speech_and_original_outside_fades(
    tmp_path: Path,
) -> None:
    original_path, target_path, original = _write_tracks(tmp_path)
    output = tmp_path / "focus.wav"

    result = render_focus(
        original_path,
        target_path,
        (TimeRange(1.0, 2.0),),
        output,
        fade_seconds=0.05,
    )
    rendered, _ = sf.read(output, dtype="float32", always_2d=True)

    assert np.array_equal(rendered[:48_000], original[:48_000])
    assert np.array_equal(rendered[96_000:], original[96_000:])
    assert rendered[60_000, 0] == pytest.approx(0.8, abs=1e-3)
    assert rendered[60_000, 1] == pytest.approx(0.8, abs=1e-3)
    assert result.gain_reduction_db == 0.0


def test_render_focus_transition_is_gradual_without_boundary_jump(tmp_path: Path) -> None:
    original_path, target_path, _ = _write_tracks(tmp_path)
    output = tmp_path / "focus.wav"

    render_focus(
        original_path,
        target_path,
        (TimeRange(1.0, 2.0),),
        output,
        fade_seconds=0.05,
    )
    rendered, _ = sf.read(output, dtype="float32", always_2d=True)

    transition = rendered[45_500:50_500, 0]
    assert np.max(np.abs(np.diff(transition))) < 0.01


def test_render_focus_reduces_only_target_gain_when_blend_would_clip(tmp_path: Path) -> None:
    original = np.full((96_000, 2), 0.8, dtype=np.float32)
    target = np.full(32_000, 1.2, dtype=np.float32)
    original_path = tmp_path / "original.wav"
    target_path = tmp_path / "target.wav"
    sf.write(original_path, original, 48_000, subtype="FLOAT")
    sf.write(target_path, target, 16_000, subtype="FLOAT")
    output = tmp_path / "focus.wav"

    result = render_focus(
        original_path,
        target_path,
        (TimeRange(0.5, 1.5),),
        output,
        fade_seconds=0.05,
    )
    rendered, _ = sf.read(output, dtype="float32", always_2d=True)

    assert np.max(np.abs(rendered)) <= 0.99901
    assert np.array_equal(rendered[:20_000], original[:20_000])
    assert result.gain_reduction_db < 0


def test_render_focus_limits_one_spike_without_attenuating_the_whole_track(
    tmp_path: Path,
) -> None:
    original = np.zeros((96_000, 2), dtype=np.float32)
    target = np.full(32_000, 0.2, dtype=np.float32)
    target[16_000] = 2.0
    original_path = tmp_path / "original.wav"
    target_path = tmp_path / "target.wav"
    output = tmp_path / "focus.wav"
    sf.write(original_path, original, 48_000, subtype="FLOAT")
    sf.write(target_path, target, 16_000, subtype="FLOAT")

    render_focus(
        original_path,
        target_path,
        (TimeRange(0.25, 1.75),),
        output,
        fade_seconds=0.05,
    )
    rendered, _ = sf.read(output, dtype="float32", always_2d=True)

    assert rendered[24_000, 0] == pytest.approx(0.2, abs=1e-3)
    assert np.max(np.abs(rendered)) <= 0.99901


def test_merge_activity_ranges_joins_tiny_gap_and_clamps_padding() -> None:
    merged = merge_activity_ranges(
        (TimeRange(0.02, 0.5), TimeRange(0.58, 1.0), TimeRange(2.0, 2.2)),
        duration_seconds=2.25,
        maximum_gap_seconds=0.1,
        padding_seconds=0.05,
    )

    assert merged == (TimeRange(0.0, 1.05), TimeRange(1.95, 2.25))


def test_render_focus_streams_without_full_file_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_path, target_path, original = _write_tracks(tmp_path)
    output = tmp_path / "focus.wav"

    def reject_full_read(*args, **kwargs):
        raise AssertionError("render_focus must stream with SoundFile")

    monkeypatch.setattr(focus_module.sf, "read", reject_full_read)
    render_focus(original_path, target_path, (TimeRange(1.0, 2.0),), output)
    with sf.SoundFile(output) as rendered:
        restored = rendered.read(dtype="float32", always_2d=True)

    assert restored.shape == original.shape


def test_target_activity_detection_uses_bounded_audio_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "long-target.wav"
    mixture = tmp_path / "long-mixture.wav"
    with sf.SoundFile(target, "w", samplerate=16_000, channels=1, subtype="FLOAT") as writer:
        block = np.zeros(16_000, dtype=np.float32)
        for _ in range(130):
            writer.write(block)
    with sf.SoundFile(mixture, "w", samplerate=16_000, channels=1, subtype="FLOAT") as writer:
        block = np.zeros(16_000, dtype=np.float32)
        for _ in range(130):
            writer.write(block)
    detector = _RecordingDetector()
    monkeypatch.setattr(enrollment_module, "SileroSpeechDetector", lambda: detector)

    detect_target_activity(target, mixture)

    assert detector.maximum_samples <= round(60.5 * 16_000)


def test_target_activity_rejects_quiet_extraction_residue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_rate = 16_000
    duration_seconds = 3
    samples = np.arange(sample_rate * duration_seconds)
    carrier = np.sin(2 * np.pi * 220 * samples / sample_rate).astype(np.float32)
    mixture = np.full(sample_rate * duration_seconds, 0.2, dtype=np.float32)
    target = 0.01 * carrier
    target[sample_rate : 2 * sample_rate] = 0.2 * carrier[
        sample_rate : 2 * sample_rate
    ]
    target_path = tmp_path / "target.wav"
    mixture_path = tmp_path / "mixture.wav"
    sf.write(target_path, target, sample_rate, subtype="FLOAT")
    sf.write(mixture_path, mixture, sample_rate, subtype="FLOAT")
    monkeypatch.setattr(
        enrollment_module,
        "SileroSpeechDetector",
        lambda: _FixedDetector((TimeRange(0.0, 3.0),)),
    )

    activity = detect_target_activity(target_path, mixture_path)

    assert len(activity) == 1
    assert 0.70 <= activity[0].start_seconds <= 1.05
    assert 1.95 <= activity[0].end_seconds <= 2.30


def test_target_activity_recovers_uniformly_quiet_valid_target_speech(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_rate = 16_000
    samples = np.arange(sample_rate * 2)
    target = 0.016 * np.sin(2 * np.pi * 220 * samples / sample_rate).astype(
        np.float32
    )
    mixture = np.full(sample_rate * 2, 0.2, dtype=np.float32)
    target_path = tmp_path / "target.wav"
    mixture_path = tmp_path / "mixture.wav"
    sf.write(target_path, target, sample_rate, subtype="FLOAT")
    sf.write(mixture_path, mixture, sample_rate, subtype="FLOAT")
    monkeypatch.setattr(
        enrollment_module,
        "SileroSpeechDetector",
        lambda: _FixedDetector((TimeRange(0.0, 2.0),)),
    )

    activity = detect_target_activity(target_path, mixture_path)

    assert activity == (TimeRange(0.0, 2.0),)


def test_target_activity_requires_aligned_mixture(tmp_path: Path) -> None:
    target = tmp_path / "target.wav"
    mixture = tmp_path / "mixture.wav"
    sf.write(target, np.zeros(16_000, dtype=np.float32), 16_000, subtype="FLOAT")
    sf.write(mixture, np.zeros(15_999, dtype=np.float32), 16_000, subtype="FLOAT")

    with pytest.raises(ValueError, match="same timeline"):
        detect_target_activity(target, mixture)


class _RecordingDetector:
    def __init__(self) -> None:
        self.maximum_samples = 0

    def speech_ranges(self, audio):
        self.maximum_samples = max(self.maximum_samples, len(audio))
        return ()


class _FixedDetector:
    def __init__(self, ranges) -> None:
        self.ranges = ranges

    def speech_ranges(self, audio):
        return self.ranges


def _write_tracks(tmp_path: Path):
    original = np.full((144_000, 2), 0.2, dtype=np.float32)
    target = np.full(48_000, 0.8, dtype=np.float32)
    original_path = tmp_path / "original.wav"
    target_path = tmp_path / "target.wav"
    sf.write(original_path, original, 48_000, subtype="FLOAT")
    sf.write(target_path, target, 16_000, subtype="FLOAT")
    return original_path, target_path, original
