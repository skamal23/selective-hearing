from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.media import InvalidVideoError, normalize_audio_timeline, probe_video


def test_probe_video_reads_real_media(sample_video: Path) -> None:
    info = probe_video(sample_video)

    assert info.path == sample_video.resolve()
    assert info.width == 320
    assert info.height == 180
    assert info.frame_rate == pytest.approx(25.0)
    assert info.duration_seconds == pytest.approx(1.0, abs=0.05)
    assert info.has_audio is True
    assert info.audio_stream is not None
    assert info.audio_stream.sample_rate == 48_000


def test_probe_video_rejects_video_without_audio(silent_video: Path) -> None:
    with pytest.raises(InvalidVideoError, match="audio"):
        probe_video(silent_video)


def test_probe_video_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidVideoError, match="does not exist"):
        probe_video(tmp_path / "missing.mp4")


def test_probe_and_normalize_choose_container_default_audio_stream(
    multi_audio_video: Path,
    tmp_path: Path,
) -> None:
    info = probe_video(multi_audio_video)
    playback = tmp_path / "playback.wav"
    processing = tmp_path / "processing.wav"

    normalize_audio_timeline(
        multi_audio_video,
        playback,
        processing,
        duration_seconds=1.0,
    )
    samples, sample_rate = sf.read(processing, dtype="float32")
    frequencies = np.fft.rfftfreq(len(samples), d=1 / sample_rate)
    peak_frequency = frequencies[int(np.argmax(np.abs(np.fft.rfft(samples))))]

    assert info.audio_stream is not None
    assert info.audio_stream.is_default is True
    assert info.audio_stream.index == 2
    assert peak_frequency == pytest.approx(880, abs=2)


def test_normalize_audio_timeline_has_exact_formats_and_sample_counts(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    playback = tmp_path / "playback.wav"
    processing = tmp_path / "processing.wav"

    normalize_audio_timeline(sample_video, playback, processing, duration_seconds=1.0)

    playback_audio, playback_rate = sf.read(playback, dtype="float32", always_2d=True)
    processing_audio, processing_rate = sf.read(
        processing, dtype="float32", always_2d=True
    )
    assert playback_rate == 48_000
    assert playback_audio.shape == (48_000, 2)
    assert processing_rate == 16_000
    assert processing_audio.shape == (16_000, 1)


def test_normalize_audio_timeline_preserves_positive_start_offset_as_silence(
    delayed_audio_video: Path,
    tmp_path: Path,
) -> None:
    info = probe_video(delayed_audio_video)
    playback = tmp_path / "playback.wav"
    processing = tmp_path / "processing.wav"

    normalize_audio_timeline(
        delayed_audio_video,
        playback,
        processing,
        duration_seconds=1.0,
    )
    playback_audio, _ = sf.read(playback, dtype="float32", always_2d=True)
    processing_audio, _ = sf.read(processing, dtype="float32")

    assert info.audio_stream is not None
    assert info.audio_stream.start_time_seconds == pytest.approx(0.25, abs=0.001)
    assert np.max(np.abs(playback_audio[: 48_000 // 5])) < 1e-5
    assert np.max(np.abs(processing_audio[: 16_000 // 5])) < 1e-5
    assert np.max(np.abs(playback_audio[14_400:24_000])) > 0.01
    assert np.max(np.abs(processing_audio[4_800:8_000])) > 0.01


def test_nonzero_container_timestamps_are_rebased_to_video_zero(
    shifted_streams_video: Path,
    tmp_path: Path,
) -> None:
    info = probe_video(shifted_streams_video)
    playback = tmp_path / "playback.wav"
    processing = tmp_path / "processing.wav"

    normalize_audio_timeline(
        shifted_streams_video,
        playback,
        processing,
        duration_seconds=info.duration_seconds,
    )
    audio, sample_rate = sf.read(processing, dtype="float32")

    assert info.start_time_seconds == pytest.approx(5.0, abs=0.001)
    assert info.duration_seconds == pytest.approx(1.0, abs=0.01)
    assert sample_rate == 16_000
    assert len(audio) == 16_000
    assert np.max(np.abs(audio[:1_000])) > 0.01


def test_audio_before_video_discards_pre_video_audio_and_keeps_alignment(
    audio_before_video: Path,
    tmp_path: Path,
) -> None:
    info = probe_video(audio_before_video)
    playback = tmp_path / "playback.wav"
    processing = tmp_path / "processing.wav"

    normalize_audio_timeline(
        audio_before_video,
        playback,
        processing,
        duration_seconds=info.duration_seconds,
    )
    audio, sample_rate = sf.read(processing, dtype="float32")
    frequencies = np.fft.rfftfreq(len(audio), d=1 / sample_rate)
    peak_frequency = frequencies[int(np.argmax(np.abs(np.fft.rfft(audio))))]

    assert info.start_time_seconds == pytest.approx(1.0, abs=0.001)
    assert info.duration_seconds == pytest.approx(1.0, abs=0.01)
    assert len(audio) == 16_000
    assert peak_frequency == pytest.approx(880, abs=2)
