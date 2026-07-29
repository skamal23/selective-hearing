from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf
import torch

from selective_hearing.active_speaker import (
    LRASDEngine,
    aligned_mfcc,
    read_visual_track,
    smooth_scores,
)
from selective_hearing.domain import FaceBox, FaceObservation, FaceTracklet


def test_aligned_mfcc_has_exactly_four_rows_per_visual_frame() -> None:
    samples = np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000).astype(np.float32)

    features = aligned_mfcc(samples, sample_rate=16_000, visual_frames=25)

    assert features.shape == (100, 13)
    assert np.all(np.isfinite(features))


def test_read_visual_track_returns_112px_grayscale_frames(tmp_path: Path) -> None:
    video = _write_face_video(tmp_path / "face.mp4", frame_count=7)

    frames = read_visual_track(video)

    assert frames.shape == (7, 112, 112)
    assert frames.dtype == np.float32


def test_smooth_scores_uses_five_frame_neighborhood_with_complete_edges() -> None:
    scores = np.arange(7, dtype=np.float32)

    smoothed = smooth_scores(scores)

    assert smoothed.tolist() == pytest.approx([1.0, 1.5, 2.0, 3.0, 4.0, 4.5, 5.0])


def test_lrasd_uses_the_six_actual_upstream_context_durations() -> None:
    assert LRASDEngine._DURATIONS_SECONDS == (1, 2, 3, 4, 5, 6)


def test_lrasd_engine_scores_exact_tracklet_span_on_cpu(tmp_path: Path) -> None:
    processing = tmp_path / "processing.wav"
    samples = 0.1 * np.sin(2 * np.pi * 440 * np.arange(32_000) / 16_000)
    sf.write(processing, samples.astype(np.float32), 16_000)
    video = _write_face_video(tmp_path / "face.mp4", frame_count=25)
    observations = tuple(
        FaceObservation(1.0 + index / 25, FaceBox(0.1, 0.1, 0.4, 0.5))
        for index in range(25)
    )
    tracklet = FaceTracklet("tracklet-1", 0, observations, video)
    engine = LRASDEngine(
        Path(__file__).parents[1] / "checkpoints/LR-ASD/pretrain_AVA.model"
    )

    scores = engine.score(processing, tracklet)

    assert len(scores) == 25
    assert np.all(np.isfinite(scores))
    assert engine.device == "cpu"


def test_lrasd_engine_scores_only_requested_bounded_window(tmp_path: Path) -> None:
    processing = tmp_path / "processing.wav"
    samples = 0.1 * np.sin(2 * np.pi * 440 * np.arange(8 * 16_000) / 16_000)
    sf.write(processing, samples.astype(np.float32), 16_000)
    video = _write_face_video(tmp_path / "face.mp4", frame_count=200)
    observations = tuple(
        FaceObservation(index / 25, FaceBox(0.1, 0.1, 0.4, 0.5))
        for index in range(200)
    )
    tracklet = FaceTracklet("tracklet-1", 0, observations, video)
    engine = LRASDEngine(
        Path(__file__).parents[1] / "checkpoints/LR-ASD/pretrain_AVA.model"
    )

    scores = engine.score_window(processing, tracklet, 2.0, 5.0)

    assert 74 <= len(scores) <= 76
    assert np.all(np.isfinite(scores))


def test_lrasd_scoring_is_chunked_and_cancellable(tmp_path: Path) -> None:
    processing = tmp_path / "processing.wav"
    sf.write(processing, np.ones(7 * 16_000, dtype=np.float32) * 0.1, 16_000)
    video = _write_face_video(tmp_path / "long-face.mp4", frame_count=175)
    tracklet = FaceTracklet(
        "tracklet-long",
        0,
        tuple(
            FaceObservation(index / 25, FaceBox(0.1, 0.1, 0.4, 0.5))
            for index in range(175)
        ),
        video,
    )
    network = _FakeNetwork()
    engine = object.__new__(LRASDEngine)
    engine._network = network

    with pytest.raises(Exception, match="cancelled"):
        engine.score(processing, tracklet, cancellation=_CancelAfterCall(network))

    assert network.maximum_visual_frames <= 25


class _FakeNetwork:
    def __init__(self) -> None:
        self.calls = 0
        self.maximum_visual_frames = 0

    def scores(self, audio, visual):
        self.calls += 1
        self.maximum_visual_frames = max(self.maximum_visual_frames, visual.shape[1])
        return torch.zeros(visual.shape[1], dtype=torch.float32)


class _CancelAfterCall:
    def __init__(self, network) -> None:
        self.network = network

    def is_cancelled(self) -> bool:
        return self.network.calls >= 1


def _write_face_video(path: Path, frame_count: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (224, 224))
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.full((224, 224, 3), 90 + index, dtype=np.uint8)
        cv2.circle(frame, (80, 90), 8, (220, 220, 220), -1)
        cv2.circle(frame, (144, 90), 8, (220, 220, 220), -1)
        writer.write(frame)
    writer.release()
    return path
