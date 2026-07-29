from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .association import FaceVoiceAssociation
from .diarization import Diarization


class StemError(RuntimeError):
    pass


class OverlapExtractor(Protocol):
    def extract_chunk(self, mixture: Sequence[float], enrollment: Sequence[float]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class TimelineRegion:
    start_seconds: float
    end_seconds: float
    speaker_ids: Tuple[str, ...]

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


def timeline_regions(diarization: Diarization) -> Tuple[TimelineRegion, ...]:
    boundaries = sorted(
        {value for segment in diarization.segments for value in (segment.start_seconds, segment.end_seconds)}
    )
    regions = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        midpoint = (start + end) / 2
        active = tuple(
            sorted(
                {
                segment.speaker_id
                for segment in diarization.segments
                if segment.start_seconds <= midpoint < segment.end_seconds
                }
            )
        )
        if not active:
            continue
        if regions and regions[-1].speaker_ids == active and math.isclose(
            regions[-1].end_seconds, start, abs_tol=1e-6
        ):
            previous = regions[-1]
            regions[-1] = TimelineRegion(previous.start_seconds, end, active)
        else:
            regions.append(TimelineRegion(start, end, active))
    return tuple(regions)


def build_enrollment(
    analysis_wav: Path,
    diarization: Diarization,
    audio_speaker_id: str,
    output_path: Path,
    *,
    minimum_seconds: float = 2.0,
    maximum_seconds: float = 10.0,
) -> Tuple[Tuple[float, float], ...]:
    if audio_speaker_id not in diarization.speaker_ids:
        raise StemError(f"Unknown diarized speaker: {audio_speaker_id}")
    clean = [
        region
        for region in timeline_regions(diarization)
        if region.speaker_ids == (audio_speaker_id,)
    ]
    available = sum(item.duration_seconds for item in clean)
    if available + 1e-6 < minimum_seconds:
        raise StemError(
            f"Speaker {audio_speaker_id} has insufficient clean speech for enrollment"
        )
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = []
    remaining = maximum_seconds
    with sf.SoundFile(analysis_wav) as source:
        if source.samplerate != 16_000 or source.channels != 1:
            raise StemError("Enrollment source must be 16 kHz mono")
        with sf.SoundFile(
            output_path,
            mode="w",
            samplerate=16_000,
            channels=1,
            subtype="FLOAT",
        ) as output:
            for region in clean:
                if remaining <= 0:
                    break
                duration = min(region.duration_seconds, remaining)
                start_sample = round(region.start_seconds * 16_000)
                count = min(round(duration * 16_000), len(source) - start_sample)
                if count <= 0:
                    continue
                source.seek(start_sample)
                audio = source.read(count, dtype="float32", always_2d=False)
                if len(audio) != count or not np.all(np.isfinite(audio)):
                    raise StemError("Could not read clean enrollment audio")
                output.write(audio)
                actual_end = region.start_seconds + count / 16_000
                selected.append((region.start_seconds, actual_end))
                remaining -= count / 16_000
    with sf.SoundFile(output_path) as result:
        if len(result) < round(minimum_seconds * 16_000):
            output_path.unlink(missing_ok=True)
            raise StemError(
                f"Speaker {audio_speaker_id} has insufficient clean speech for enrollment"
            )
    return tuple(selected)


def render_target_stems(
    playback_wav: Path,
    analysis_wav: Path,
    diarization: Diarization,
    associations: Sequence[FaceVoiceAssociation],
    enrollment_paths: Mapping[str, Path],
    output_dir: Path,
    *,
    extractor: Optional[OverlapExtractor],
    overlap_context_seconds: float = 0.5,
    fade_seconds: float = 0.02,
) -> Mapping[str, Path]:
    if overlap_context_seconds < 0 or fade_seconds < 0:
        raise ValueError("stem context and fade durations must be non-negative")
    ready = [
        item
        for item in associations
        if item.status == "ready" and item.audio_speaker_id is not None
    ]
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(playback_wav) as playback:
        if playback.samplerate != 48_000 or playback.channels != 2:
            raise StemError("Playback audio must be 48 kHz stereo")
        total_samples = len(playback)
        output_subtype = playback.subtype
    with sf.SoundFile(analysis_wav) as analysis:
        if analysis.samplerate != 16_000 or analysis.channels != 1:
            raise StemError("Analysis audio must be 16 kHz mono")
        analysis_samples = len(analysis)
    expected_analysis = round(total_samples / 3)
    if abs(analysis_samples - expected_analysis) > 2:
        raise StemError("Playback and analysis audio must share one timeline")

    paths = {item.person_id: output_dir / f"focus-{item.person_id}.wav" for item in ready}
    for path in paths.values():
        _create_silent_wav(path, total_samples, subtype=output_subtype)

    region_list = timeline_regions(diarization)
    for association in ready:
        assert association.audio_speaker_id is not None
        person_id = association.person_id
        target_id = association.audio_speaker_id
        path = paths[person_id]
        enrollment = None
        if target_id in enrollment_paths:
            enrollment, rate = sf.read(
                enrollment_paths[target_id], dtype="float32", always_2d=False
            )
            enrollment = np.asarray(enrollment, dtype=np.float32)
            if rate != 16_000 or enrollment.ndim != 1 or not np.all(np.isfinite(enrollment)):
                raise StemError(f"Invalid enrollment for {target_id}")

        for region in region_list:
            if target_id not in region.speaker_ids:
                continue
            if region.speaker_ids == (target_id,):
                _copy_playback_region(
                    playback_wav,
                    path,
                    region.start_seconds,
                    region.end_seconds,
                    fade_seconds,
                )
                continue
            if extractor is None or enrollment is None:
                continue
            for start, end in _split_region(region.start_seconds, region.end_seconds, 24.0):
                try:
                    estimate = _extract_overlap(
                        analysis_wav,
                        extractor,
                        enrollment,
                        start,
                        end,
                        diarization.duration_seconds,
                        overlap_context_seconds,
                    )
                    _write_mono_region(path, estimate, start, end, fade_seconds)
                except Exception:
                    # Accuracy first: a failed estimate remains silent rather than leaking a voice.
                    continue
    return paths


def _extract_overlap(
    analysis_wav: Path,
    extractor: OverlapExtractor,
    enrollment: np.ndarray,
    start: float,
    end: float,
    duration: float,
    context: float,
) -> np.ndarray:
    padded_start = max(0.0, start - context)
    padded_end = min(duration, end + context)
    first = round(padded_start * 16_000)
    count = round((padded_end - padded_start) * 16_000)
    with sf.SoundFile(analysis_wav) as source:
        source.seek(first)
        mixture = source.read(count, dtype="float32", always_2d=False)
    if len(mixture) != count:
        raise StemError("Could not read complete overlap audio")
    estimate = np.asarray(extractor.extract_chunk(mixture, enrollment), dtype=np.float32)
    if estimate.shape != (count,) or not np.all(np.isfinite(estimate)):
        raise StemError("Overlap extractor produced invalid audio")
    core_start = round((start - padded_start) * 16_000)
    core_count = round((end - start) * 16_000)
    core = estimate[core_start : core_start + core_count]
    if len(core) != core_count:
        raise StemError("Overlap extractor did not cover the target interval")
    return core


def _create_silent_wav(path: Path, sample_count: int, *, subtype: str) -> None:
    zero = np.zeros((min(sample_count, 48_000), 2), dtype=np.float32)
    with sf.SoundFile(path, "w", samplerate=48_000, channels=2, subtype=subtype) as output:
        remaining = sample_count
        while remaining:
            count = min(remaining, len(zero))
            output.write(zero[:count])
            remaining -= count


def _copy_playback_region(
    source_path: Path,
    destination_path: Path,
    start_seconds: float,
    end_seconds: float,
    fade_seconds: float,
) -> None:
    first = round(start_seconds * 48_000)
    count = round((end_seconds - start_seconds) * 48_000)
    with sf.SoundFile(source_path) as source:
        count = min(count, len(source) - first)
        source.seek(first)
        audio = source.read(count, dtype="float32", always_2d=True)
    _apply_fades(audio, round(fade_seconds * 48_000))
    _write_stereo(destination_path, first, audio)


def _write_mono_region(
    destination_path: Path,
    audio16: np.ndarray,
    start_seconds: float,
    end_seconds: float,
    fade_seconds: float,
) -> None:
    audio48 = resample_poly(audio16, 3, 1).astype(np.float32, copy=False)
    expected = round((end_seconds - start_seconds) * 48_000)
    if len(audio48) < expected:
        audio48 = np.pad(audio48, (0, expected - len(audio48)))
    audio48 = audio48[:expected]
    stereo = np.column_stack((audio48, audio48))
    _apply_fades(stereo, round(fade_seconds * 48_000))
    _write_stereo(destination_path, round(start_seconds * 48_000), stereo)


def _write_stereo(path: Path, first_sample: int, audio: np.ndarray) -> None:
    if not len(audio):
        return
    with sf.SoundFile(path, mode="r+") as output:
        output.seek(first_sample)
        output.write(audio[: max(0, len(output) - first_sample)])


def _apply_fades(audio: np.ndarray, samples: int) -> None:
    count = min(samples, len(audio) // 2)
    if count <= 0:
        return
    phase = np.linspace(0.0, np.pi / 2, count, dtype=np.float32)
    fade_in = np.sin(phase) ** 2
    fade_out = np.cos(phase) ** 2
    if audio.ndim == 2:
        fade_in = fade_in[:, None]
        fade_out = fade_out[:, None]
    audio[:count] *= fade_in
    audio[-count:] *= fade_out


def _split_region(start: float, end: float, maximum_seconds: float):
    current = start
    while current < end:
        following = min(current + maximum_seconds, end)
        yield current, following
        current = following
