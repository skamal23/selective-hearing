from __future__ import annotations

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

from .domain import AudioStreamInfo, VideoInfo
from .extraction import InvalidStemError, validate_audio


class InvalidVideoError(ValueError):
    pass


class AudioNormalizationError(RuntimeError):
    pass


def probe_video(path: Path) -> VideoInfo:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise InvalidVideoError(f"Video does not exist: {resolved}")

    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(resolved),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError, OSError) as error:
        raise InvalidVideoError(f"Could not read video: {resolved.name}") from error

    streams = payload.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if video is None:
        raise InvalidVideoError("The selected file does not contain video")
    if not audio_streams:
        raise InvalidVideoError("The selected video does not contain audio")

    try:
        container_duration = float(payload["format"]["duration"])
        container_start = float(payload["format"].get("start_time", 0.0))
        video_start = float(video.get("start_time", payload["format"].get("start_time", 0.0)))
        duration = float(video.get("duration", container_duration - video_start))
        frame_rate = float(Fraction(video["avg_frame_rate"]))
        width = int(video["width"])
        height = int(video["height"])
        selected_audio = next(
            (
                stream
                for stream in audio_streams
                if stream.get("disposition", {}).get("default") == 1
            ),
            audio_streams[0],
        )
        audio_info = AudioStreamInfo(
            index=int(selected_audio["index"]),
            start_time_seconds=float(selected_audio.get("start_time", 0.0)),
            sample_rate=int(selected_audio["sample_rate"]),
            channels=int(selected_audio["channels"]),
            is_default=selected_audio.get("disposition", {}).get("default") == 1,
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise InvalidVideoError("The selected video has invalid media metadata") from error

    if (
        not math.isfinite(duration)
        or not math.isfinite(video_start)
        or not math.isfinite(container_start)
        or not math.isfinite(frame_rate)
        or duration <= 0
        or frame_rate <= 0
        or width <= 0
        or height <= 0
    ):
        raise InvalidVideoError("The selected video has invalid media metadata")

    return VideoInfo(
        path=resolved,
        width=width,
        height=height,
        frame_rate=frame_rate,
        container_start_time_seconds=container_start,
        start_time_seconds=video_start,
        duration_seconds=duration,
        has_audio=True,
        audio_stream=audio_info,
    )


def normalize_audio_timeline(
    video_path: Path,
    playback_wav: Path,
    processing_wav: Path,
    duration_seconds: float,
) -> None:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("normalization duration must be finite and positive")
    playback_wav = playback_wav.expanduser().resolve()
    processing_wav = processing_wav.expanduser().resolve()
    if playback_wav == processing_wav:
        raise ValueError("playback and processing outputs must be different files")
    info = probe_video(video_path)
    if info.audio_stream is None:
        raise InvalidVideoError("The selected video does not contain audio")

    playback_samples = round(duration_seconds * 48_000)
    processing_samples = round(duration_seconds * 16_000)
    playback_wav.parent.mkdir(parents=True, exist_ok=True)
    processing_wav.parent.mkdir(parents=True, exist_ok=True)
    stream = info.audio_stream.index
    video_offset = f"{info.start_time_seconds - info.container_start_time_seconds:.9f}"
    filter_graph = (
        f"[0:{stream}]asplit=2[playback-in][processing-in];"
        f"[playback-in]asetpts=PTS-{video_offset}/TB,"
        f"aresample=48000:async=1:first_pts=0,"
        f"aformat=sample_rates=48000:channel_layouts=stereo,apad,"
        f"atrim=end_sample={playback_samples},asetpts=N/SR/TB[playback];"
        f"[processing-in]asetpts=PTS-{video_offset}/TB,"
        f"aresample=16000:async=1:first_pts=0,"
        f"aformat=sample_rates=16000:channel_layouts=mono,apad,"
        f"atrim=end_sample={processing_samples},asetpts=N/SR/TB[processing]"
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(info.path),
        "-filter_complex",
        filter_graph,
        "-map",
        "[playback]",
        "-c:a",
        "pcm_s16le",
        str(playback_wav),
        "-map",
        "[processing]",
        "-c:a",
        "pcm_s16le",
        str(processing_wav),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        validate_audio(
            playback_wav,
            sample_rate=48_000,
            channels=2,
            expected_sample_count=playback_samples,
            require_signal=True,
        )
        validate_audio(
            processing_wav,
            sample_rate=16_000,
            channels=1,
            expected_sample_count=processing_samples,
            require_signal=True,
        )
    except (subprocess.CalledProcessError, OSError, InvalidStemError) as error:
        playback_wav.unlink(missing_ok=True)
        processing_wav.unlink(missing_ok=True)
        details = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else str(error)
        raise AudioNormalizationError(f"Could not normalize audio timeline: {details}") from error
