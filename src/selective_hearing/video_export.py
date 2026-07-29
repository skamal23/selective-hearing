from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

from .domain import TimeRange


def prepare_speaking_ranges(
    activity: Sequence[TimeRange],
    *,
    duration_seconds: float,
    padding_seconds: float = 0.20,
    merge_gap_seconds: float = 0.35,
    minimum_clip_seconds: float = 0.12,
) -> Tuple[TimeRange, ...]:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("video duration must be finite and positive")
    settings = (padding_seconds, merge_gap_seconds, minimum_clip_seconds)
    if any(not math.isfinite(value) or value < 0 for value in settings):
        raise ValueError("speaking clip settings must be finite and non-negative")

    padded = sorted(
        (
            TimeRange(
                max(0.0, item.start_seconds - padding_seconds),
                min(duration_seconds, item.end_seconds + padding_seconds),
            )
            for item in activity
            if min(duration_seconds, item.end_seconds + padding_seconds)
            > max(0.0, item.start_seconds - padding_seconds)
        ),
        key=lambda item: (item.start_seconds, item.end_seconds),
    )
    if not padded:
        return ()

    merged = [padded[0]]
    for item in padded[1:]:
        previous = merged[-1]
        if item.start_seconds - previous.end_seconds <= merge_gap_seconds:
            merged[-1] = TimeRange(
                previous.start_seconds,
                max(previous.end_seconds, item.end_seconds),
            )
        else:
            merged.append(item)
    return tuple(
        item
        for item in merged
        if item.end_seconds - item.start_seconds >= minimum_clip_seconds
    )


def build_speaking_filter(ranges: Sequence[TimeRange]) -> str:
    if not ranges:
        raise ValueError("speaking clip export requires at least one range")
    filters = []
    concat_inputs = []
    for index, item in enumerate(ranges):
        start = _format_seconds(item.start_seconds)
        end = _format_seconds(item.end_seconds)
        duration = item.end_seconds - item.start_seconds
        fade = min(0.02, duration / 4)
        fade_out_start = max(duration - fade, 0.0)
        filters.append(
            f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[v{index}]"
        )
        filters.append(
            f"[1:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={_format_seconds(fade)},"
            f"afade=t=out:st={_format_seconds(fade_out_start)}:d={_format_seconds(fade)}"
            f"[a{index}]"
        )
        concat_inputs.append(f"[v{index}][a{index}]")
    filters.append(
        "".join(concat_inputs)
        + f"concat=n={len(ranges)}:v=1:a=1[outv][outa]"
    )
    return ";\n".join(filters) + "\n"


def mp4_export_arguments(
    source_video: Path,
    isolated_audio: Path,
    filter_script: Path,
    destination: Path,
) -> Tuple[str, ...]:
    return (
        "-y",
        "-v",
        "error",
        "-i",
        str(source_video.expanduser().resolve()),
        "-i",
        str(isolated_audio.expanduser().resolve()),
        "-filter_complex_script",
        str(filter_script.expanduser().resolve()),
        "-map",
        "[outv]",
        "-map",
        "[outa]",
        "-map_metadata",
        "0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(destination.expanduser().resolve()),
    )


def _format_seconds(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"
