from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from selective_hearing.domain import (
    FaceBox,
    FaceObservation,
    FaceTracklet,
    TimeRange,
)
from selective_hearing.face_identity import merge_tracklets
from selective_hearing.focus import render_focus
from selective_hearing.pipeline import prepare_video


def test_source_referenced_focus_survives_offscreen_gap_and_restores_silence(
    tmp_path: Path,
) -> None:
    sample_rate = 16_000
    seconds = 6
    time = np.arange(seconds * sample_rate, dtype=np.float32) / sample_rate
    target_gate = _gate(time, ((1.0, 2.0), (3.0, 5.0)))
    other_gate = _gate(time, ((0.0, 1.0), (2.0, 3.0), (5.0, 6.0)))
    target = 0.22 * np.sin(2 * np.pi * 310 * time) * target_gate
    other = 0.18 * np.sin(2 * np.pi * 730 * time) * other_gate
    mixture = target + other

    original = np.repeat(
        resample_poly(mixture, 3, 1).astype(np.float32)[:, np.newaxis],
        2,
        axis=1,
    )
    original_path = tmp_path / "original.wav"
    target_path = tmp_path / "target.wav"
    focus_path = tmp_path / "focus.wav"
    sf.write(original_path, original, 48_000, subtype="FLOAT")
    sf.write(target_path, target, sample_rate, subtype="FLOAT")

    first = _tracklet(tmp_path, "target-before", 0, 0.0, 0.8, (1.0, 0.0))
    second = _tracklet(tmp_path, "target-after", 1, 3.0, 3.8, (0.99, 0.01))
    people = merge_tracklets((first, second))

    assert len(people) == 1
    assert people[0].tracklet_ids == ("target-before", "target-after")
    assert not any(1.0 <= item.time_seconds < 3.0 for item in people[0].observations)

    activity = (TimeRange(1.0, 2.0), TimeRange(3.0, 5.0))
    render_focus(original_path, target_path, activity, focus_path, fade_seconds=0.05)
    focused, focused_rate = sf.read(focus_path, dtype="float32", always_2d=True)
    expected_target = np.repeat(
        resample_poly(target, 3, 1).astype(np.float32)[:, np.newaxis],
        2,
        axis=1,
    )

    assert focused_rate == 48_000
    assert len(focused) == seconds * focused_rate
    assert np.max(np.abs(focused[_samples(1.2, 1.8)] - expected_target[_samples(1.2, 1.8)])) < 2e-4
    assert np.max(np.abs(focused[_samples(4.2, 4.8)] - expected_target[_samples(4.2, 4.8)])) < 2e-4
    assert np.array_equal(focused[_samples(2.2, 2.8)], original[_samples(2.2, 2.8)])
    assert np.array_equal(focused[_samples(5.2, 5.8)], original[_samples(5.2, 5.8)])


@pytest.mark.real_model
def test_real_pipeline_outputs_exact_original_outside_focus_activity(tmp_path: Path) -> None:
    source_value = os.environ.get("SELECTIVE_HEARING_REAL_VIDEO")
    if not source_value:
        pytest.skip("set SELECTIVE_HEARING_REAL_VIDEO to run the real checkpoint stack")
    source = Path(source_value).expanduser().resolve()
    if not source.is_file():
        pytest.fail(f"real video does not exist: {source}")
    output_value = os.environ.get("SELECTIVE_HEARING_REAL_OUTPUT")
    output_root = (
        Path(output_value).expanduser().resolve()
        if output_value
        else tmp_path / "real-projects"
    )

    project = prepare_video(source, output_root)

    original_track = next(track for track in project.audio_tracks if track.track_id == "original")
    original, original_rate = sf.read(original_track.path, dtype="float32", always_2d=True)
    assert original_rate == 48_000
    assert len(original) == round(project.duration_seconds * original_rate)
    ready_people = [person for person in project.speakers if person.voice_status == "ready"]
    assert ready_people
    for person in ready_people:
        focus_track = next(
            track for track in project.audio_tracks if track.speaker_id == person.speaker_id
        )
        focused, focus_rate = sf.read(focus_track.path, dtype="float32", always_2d=True)
        assert focus_rate == original_rate
        assert focused.shape == original.shape
        outside = np.ones(len(original), dtype=bool)
        for item in person.activity:
            start = max(0, round((item.start_seconds - 0.08) * original_rate))
            end = min(len(original), round((item.end_seconds + 0.08) * original_rate))
            outside[start:end] = False
        assert np.array_equal(focused[outside], original[outside])


def _tracklet(
    root: Path,
    tracklet_id: str,
    scene_index: int,
    start: float,
    end: float,
    embedding: tuple[float, ...],
) -> FaceTracklet:
    mouth = root / f"{tracklet_id}.mp4"
    thumbnail = root / f"{tracklet_id}.jpg"
    mouth.touch()
    thumbnail.touch()
    times = np.arange(start, end, 0.04)
    return FaceTracklet(
        tracklet_id,
        scene_index,
        tuple(
            FaceObservation(float(value), FaceBox(0.25, 0.2, 0.25, 0.45))
            for value in times
        ),
        mouth,
        representative_embedding=embedding,
        thumbnail_path=thumbnail,
        quality_score=0.9,
    )


def _gate(time: np.ndarray, ranges: tuple[tuple[float, float], ...]) -> np.ndarray:
    result = np.zeros_like(time)
    for start, end in ranges:
        result[(time >= start) & (time < end)] = 1.0
    return result


def _samples(start: float, end: float) -> slice:
    return slice(round(start * 48_000), round(end * 48_000))
