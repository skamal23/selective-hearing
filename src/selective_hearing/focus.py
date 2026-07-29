from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import soundfile as sf

from .domain import TimeRange
from .extraction import validate_audio


@dataclass(frozen=True)
class FocusRenderResult:
    path: Path
    gain_reduction_db: float


def detect_target_activity(
    target_wav: Path,
    mixture_wav: Path,
) -> Tuple[TimeRange, ...]:
    from .enrollment import SileroSpeechDetector

    detector = SileroSpeechDetector()
    raw = []
    try:
        target_info = sf.info(target_wav)
        mixture_info = sf.info(mixture_wav)
    except (RuntimeError, OSError) as error:
        raise ValueError("target activity audio could not be read") from error
    for label, info in (("target", target_info), ("mixture", mixture_info)):
        if info.samplerate != 16_000 or info.channels != 1:
            raise ValueError(f"{label} activity input must be 16 kHz mono")
    if target_info.frames != mixture_info.frames:
        raise ValueError("target and mixture activity inputs must share the same timeline")
    if target_info.frames <= 0:
        raise ValueError("target activity input must not be empty")

    with sf.SoundFile(target_wav) as source:
        if source.samplerate != 16_000 or source.channels != 1:
            raise ValueError("target activity input must be 16 kHz mono")
        sample_count = len(source)
        block_samples = 60 * source.samplerate
        overlap_samples = source.samplerate // 2
        start = 0
        while start < sample_count:
            source.seek(start)
            audio = source.read(
                min(block_samples + overlap_samples, sample_count - start),
                dtype="float32",
                always_2d=False,
            )
            offset = start / source.samplerate
            raw.extend(
                TimeRange(item.start_seconds + offset, item.end_seconds + offset)
                for item in detector.speech_ranges(np.asarray(audio, dtype=np.float32))
            )
            start += block_samples
    speech_activity = merge_activity_ranges(
        raw,
        duration_seconds=sample_count / 16_000,
        maximum_gap_seconds=0.15,
        padding_seconds=0.05,
    )
    strict_activity = _filter_activity_by_relative_energy(
        target_wav,
        mixture_wav,
        speech_activity,
        sample_count=sample_count,
    )
    quiet_candidates = tuple(
        candidate
        for candidate in speech_activity
        if not any(_ranges_overlap(candidate, accepted) for accepted in strict_activity)
    )
    quiet_activity = _filter_activity_by_relative_energy(
        target_wav,
        mixture_wav,
        quiet_candidates,
        sample_count=sample_count,
        minimum_rms_ratio=0.05,
    )
    return merge_activity_ranges(
        strict_activity + quiet_activity,
        duration_seconds=sample_count / 16_000,
        maximum_gap_seconds=0.08,
        padding_seconds=0.0,
    )


def _ranges_overlap(first: TimeRange, second: TimeRange) -> bool:
    return (
        first.start_seconds < second.end_seconds
        and second.start_seconds < first.end_seconds
    )


def _filter_activity_by_relative_energy(
    target_wav: Path,
    mixture_wav: Path,
    activity: Sequence[TimeRange],
    *,
    sample_count: int,
    minimum_rms_ratio: float = 0.10,
) -> Tuple[TimeRange, ...]:
    if not activity:
        return ()
    sample_rate = 16_000
    frame_samples = sample_rate // 100
    smoothing_frames = 51
    smoothing_half = smoothing_frames // 2
    block_frames = 60 * 100
    total_frames = math.ceil(sample_count / frame_samples)
    duration_seconds = sample_count / sample_rate
    result = []
    run_start = None

    with sf.SoundFile(target_wav) as target_source, sf.SoundFile(
        mixture_wav
    ) as mixture_source:
        for block_start in range(0, total_frames, block_frames):
            block_end = min(block_start + block_frames, total_frames)
            context_start = max(0, block_start - smoothing_half)
            context_end = min(total_frames, block_end + smoothing_half)
            start_sample = context_start * frame_samples
            read_count = min(
                (context_end - context_start) * frame_samples,
                sample_count - start_sample,
            )
            target_source.seek(start_sample)
            mixture_source.seek(start_sample)
            target = target_source.read(read_count, dtype="float32", always_2d=False)
            mixture = mixture_source.read(read_count, dtype="float32", always_2d=False)
            target_power = _frame_power(target, context_end - context_start, frame_samples)
            mixture_power = _frame_power(
                mixture, context_end - context_start, frame_samples
            )
            left_padding = max(0, smoothing_half - (block_start - context_start))
            right_padding = max(0, smoothing_half - (context_end - block_end))
            target_power = _smooth_power(
                target_power,
                smoothing_frames,
                left_padding,
                right_padding,
            )
            mixture_power = _smooth_power(
                mixture_power,
                smoothing_frames,
                left_padding,
                right_padding,
            )
            ratio = np.sqrt(target_power / np.maximum(mixture_power, 1e-8))
            centers = (np.arange(block_start, block_end) + 0.5) / 100
            candidate = np.zeros(block_end - block_start, dtype=bool)
            for item in activity:
                if item.end_seconds <= centers[0] or item.start_seconds > centers[-1]:
                    continue
                candidate |= (centers >= item.start_seconds) & (
                    centers < item.end_seconds
                )
            accepted = candidate & (ratio >= minimum_rms_ratio)
            for offset, active in enumerate(accepted):
                frame = block_start + offset
                if active and run_start is None:
                    run_start = frame
                elif not active and run_start is not None:
                    result.append(TimeRange(run_start / 100, frame / 100))
                    run_start = None
    if run_start is not None:
        result.append(TimeRange(run_start / 100, duration_seconds))
    return merge_activity_ranges(
        result,
        duration_seconds=duration_seconds,
        maximum_gap_seconds=0.08,
        padding_seconds=0.0,
    )


def _frame_power(
    audio: np.ndarray,
    frame_count: int,
    frame_samples: int,
) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("target activity audio must contain finite mono samples")
    padded = np.zeros(frame_count * frame_samples, dtype=np.float32)
    padded[: len(values)] = values
    frames = padded.reshape(frame_count, frame_samples).astype(np.float64)
    counts = np.full(frame_count, frame_samples, dtype=np.float64)
    if len(values) % frame_samples:
        counts[-1] = len(values) % frame_samples
    return np.sum(frames * frames, axis=1) / counts


def _smooth_power(
    power: np.ndarray,
    smoothing_frames: int,
    left_padding: int,
    right_padding: int,
) -> np.ndarray:
    padded = np.pad(power, (left_padding, right_padding), mode="edge")
    kernel = np.full(smoothing_frames, 1 / smoothing_frames, dtype=np.float64)
    return np.convolve(padded, kernel, mode="valid")


def merge_activity_ranges(
    activity: Sequence[TimeRange],
    *,
    duration_seconds: float,
    maximum_gap_seconds: float = 0.15,
    padding_seconds: float = 0.05,
) -> Tuple[TimeRange, ...]:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("activity duration must be finite and positive")
    if maximum_gap_seconds < 0 or padding_seconds < 0:
        raise ValueError("activity merge settings must be non-negative")
    if not activity:
        return ()
    ordered = sorted(activity, key=lambda item: (item.start_seconds, item.end_seconds))
    merged = []
    start = ordered[0].start_seconds
    end = ordered[0].end_seconds
    for item in ordered[1:]:
        if item.start_seconds - end <= maximum_gap_seconds:
            end = max(end, item.end_seconds)
        else:
            merged.append((start, end))
            start, end = item.start_seconds, item.end_seconds
    merged.append((start, end))

    padded = [
        (
            max(0.0, start - padding_seconds),
            min(duration_seconds, end + padding_seconds),
        )
        for start, end in merged
    ]
    result = []
    for start, end in padded:
        if result and start <= result[-1][1]:
            previous_start, previous_end = result[-1]
            result[-1] = (previous_start, max(previous_end, end))
        elif end > start:
            result.append((start, end))
    return tuple(TimeRange(start, end) for start, end in result)


def render_focus(
    original_wav: Path,
    target_wav: Path,
    activity: Sequence[TimeRange],
    output_wav: Path,
    *,
    fade_seconds: float = 0.08,
) -> FocusRenderResult:
    if fade_seconds < 0:
        raise ValueError("focus fade must be non-negative")
    output_wav = output_wav.expanduser().resolve()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    try:
        original_info = sf.info(original_wav)
        target_info = sf.info(target_wav)
    except (RuntimeError, OSError) as error:
        raise ValueError("focus audio could not be read") from error
    if original_info.samplerate != 48_000 or original_info.channels != 2:
        raise ValueError("original focus audio must be 48 kHz stereo")
    if target_info.samplerate != 16_000 or target_info.channels != 1:
        raise ValueError("isolated target audio must be 16 kHz mono")
    sample_count = original_info.frames
    target_48k = _resample_target(target_wav, output_wav.parent, sample_count)
    minimum_limiter_gain = 1.0
    with tempfile.NamedTemporaryFile(
        prefix=f".{output_wav.stem}.",
        suffix=".wav",
        dir=output_wav.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with sf.SoundFile(original_wav) as original_source, sf.SoundFile(
            target_48k
        ) as target_source, sf.SoundFile(
            temporary_path,
            mode="w",
            samplerate=48_000,
            channels=2,
            subtype="FLOAT",
        ) as output:
            start_sample = 0
            while start_sample < sample_count:
                original = original_source.read(
                    min(10 * 48_000, sample_count - start_sample),
                    dtype="float32",
                    always_2d=True,
                )
                target = target_source.read(
                    len(original), dtype="float32", always_2d=False
                )
                mask = _activity_mask_segment(
                    start_sample,
                    len(original),
                    activity,
                    48_000,
                    fade_seconds,
                )
                rendered = original.copy()
                selected = mask > 0
                if np.any(selected):
                    weights = mask[selected, np.newaxis]
                    blended = original[selected] * (1 - weights) + target[
                        selected, np.newaxis
                    ] * weights
                    peak = np.max(np.abs(blended), axis=1)
                    clipping = peak > 0.999
                    if np.any(clipping):
                        minimum_limiter_gain = min(
                            minimum_limiter_gain,
                            float(np.min(0.999 / peak[clipping])),
                        )
                        blended = np.clip(blended, -0.999, 0.999)
                    rendered[selected] = blended
                if not np.all(np.isfinite(rendered)) or float(
                    np.max(np.abs(rendered), initial=0.0)
                ) > 1.00001:
                    raise RuntimeError("focus renderer produced invalid or clipping audio")
                output.write(rendered)
                start_sample += len(original)
        validate_audio(
            temporary_path,
            sample_rate=48_000,
            channels=2,
            expected_sample_count=sample_count,
        )
        temporary_path.replace(output_wav)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        target_48k.unlink(missing_ok=True)
    gain_reduction_db = (
        0.0
        if minimum_limiter_gain == 1.0
        else 20 * math.log10(minimum_limiter_gain)
    )
    return FocusRenderResult(output_wav, gain_reduction_db)


def _resample_target(target_wav: Path, output_dir: Path, sample_count: int) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix=".target-48k.", suffix=".wav", dir=output_dir, delete=False
    ) as temporary:
        path = Path(temporary.name)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(target_wav),
        "-af",
        f"aresample=48000,apad,atrim=end_sample={sample_count}",
        "-c:a",
        "pcm_f32le",
        str(path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        validate_audio(
            path,
            sample_rate=48_000,
            channels=1,
            expected_sample_count=sample_count,
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def _activity_mask(
    sample_count: int,
    activity: Sequence[TimeRange],
    sample_rate: int,
    fade_seconds: float,
) -> np.ndarray:
    return _activity_mask_segment(0, sample_count, activity, sample_rate, fade_seconds)


def _activity_mask_segment(
    block_start: int,
    block_count: int,
    activity: Sequence[TimeRange],
    sample_rate: int,
    fade_seconds: float,
) -> np.ndarray:
    mask = np.zeros(block_count, dtype=np.float32)
    block_end = block_start + block_count
    fade_samples = round(fade_seconds * sample_rate)
    for item in activity:
        start = max(round(item.start_seconds * sample_rate), 0)
        end = max(round(item.end_seconds * sample_rate), 0)
        if end <= start:
            continue
        local_fade = min(fade_samples, max((end - start) // 2, 0))
        attack_end = start + local_fade
        release_start = end - local_fade
        active_left = max(attack_end, block_start)
        active_right = min(release_start, block_end)
        if active_right > active_left:
            mask[active_left - block_start : active_right - block_start] = 1.0
        attack_left = max(start, block_start)
        attack_right = min(attack_end, block_end)
        attack_count = attack_end - start
        if attack_count and attack_right > attack_left:
            indices = np.arange(attack_left, attack_right, dtype=np.float32)
            phase = (indices - start + 1) / attack_count * (np.pi / 2)
            local = slice(attack_left - block_start, attack_right - block_start)
            mask[local] = np.maximum(
                mask[local],
                np.sin(phase) ** 2,
            )
        release_count = end - release_start
        release_left = max(release_start, block_start)
        release_right = min(end, block_end)
        if release_count and release_right > release_left:
            indices = np.arange(release_left, release_right, dtype=np.float32)
            phase = (indices - release_start + 1) / release_count * (np.pi / 2)
            local = slice(release_left - block_start, release_right - block_start)
            mask[local] = np.maximum(
                mask[local],
                np.cos(phase) ** 2,
            )
    return mask
