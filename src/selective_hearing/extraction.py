from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import soundfile as sf

from .domain import SpeakerTrack

ProgressCallback = Callable[[float, str], None]


class InvalidStemError(RuntimeError):
    pass


class ExtractionEngine(Protocol):
    def extract(
        self,
        video_path: Path,
        speaker_track: SpeakerTrack,
        output_wav: Path,
        progress: ProgressCallback | None = None,
    ) -> None:
        ...


def extract_original_audio(video_path: Path, output_wav: Path) -> None:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ],
        check=True,
    )


def validate_stem(
    path: Path,
    expected_duration_seconds: float,
    tolerance_seconds: float = 0.05,
    require_signal: bool = False,
) -> None:
    expected_samples = round(expected_duration_seconds * 16_000)
    tolerance_samples = round(tolerance_seconds * 16_000)
    validate_audio(
        path,
        sample_rate=16_000,
        channels=1,
        expected_sample_count=expected_samples,
        sample_tolerance=tolerance_samples,
        require_signal=require_signal,
    )


def validate_audio(
    path: Path,
    *,
    sample_rate: int,
    channels: int,
    expected_sample_count: int,
    sample_tolerance: int = 0,
    require_signal: bool = False,
) -> None:
    if not path.is_file():
        raise InvalidStemError(f"Stem was not created: {path}")
    try:
        source = sf.SoundFile(path)
    except (RuntimeError, OSError) as error:
        raise InvalidStemError(f"Stem could not be read: {path}") from error
    peak = 0.0
    with source:
        if source.samplerate != sample_rate:
            raise InvalidStemError(f"Stem sample rate must be {sample_rate} Hz")
        if source.channels != channels:
            raise InvalidStemError(f"Stem must contain {channels} audio channel(s)")
        if abs(len(source) - expected_sample_count) > sample_tolerance:
            raise InvalidStemError(
                f"Stem duration has {len(source)} samples; expected {expected_sample_count}"
            )
        while True:
            block = source.read(10 * sample_rate, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            if not np.all(np.isfinite(block)):
                raise InvalidStemError("Stem contains non-finite samples")
            peak = max(peak, float(np.max(np.abs(block))))
    if require_signal and peak < 1e-5:
        raise InvalidStemError("Stem is silent")
