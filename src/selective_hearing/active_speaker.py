from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
import python_speech_features
import soundfile as sf
import torch

from .domain import FaceTracklet
from .vendor.lr_asd import LRASDNetwork


class ActiveSpeakerError(RuntimeError):
    pass


class LRASDEngine:
    device = "cpu"
    _DURATIONS_SECONDS = (1, 2, 3, 4, 5, 6)

    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"LR-ASD checkpoint does not exist: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or len(state) != 168:
            raise ActiveSpeakerError("LR-ASD checkpoint must contain exactly 168 parameters")
        self._network = LRASDNetwork().cpu()
        self._network.load_state_dict(state, strict=True)
        self._network.eval()

    def score(
        self,
        processing_wav: Path,
        tracklet: FaceTracklet,
        cancellation=None,
    ) -> Tuple[float, ...]:
        frame_count = _visual_frame_count(tracklet.mouth_video_path)
        if frame_count == 0 or not tracklet.observations:
            raise ActiveSpeakerError("tracklet has no visual observations")
        start_sample = round(tracklet.observations[0].time_seconds * 16_000)
        score_sum = np.zeros(frame_count, dtype=np.float32)
        try:
            source = sf.SoundFile(processing_wav)
        except (OSError, RuntimeError) as error:
            raise ActiveSpeakerError(f"could not read processing audio: {processing_wav}") from error
        with source:
            if source.samplerate != 16_000 or source.channels != 1:
                raise ActiveSpeakerError("processing audio must be 16 kHz mono")
            with torch.inference_mode():
                for duration in self._DURATIONS_SECONDS:
                    frame_offset = 0
                    for visual in iter_visual_track(
                        tracklet.mouth_video_path,
                        frames_per_chunk=duration * 25,
                    ):
                        if cancellation is not None and cancellation.is_cancelled():
                            raise ActiveSpeakerError("Active-speaker scoring was cancelled")
                        sample_count = len(visual) * (16_000 // 25)
                        source.seek(min(start_sample + frame_offset * 640, len(source)))
                        segment = source.read(
                            sample_count,
                            dtype="int16",
                            always_2d=False,
                        )
                        if len(segment) < sample_count:
                            segment = np.pad(segment, (0, sample_count - len(segment)))
                        features = aligned_mfcc(segment, 16_000, len(visual))
                        output = self._network.scores(
                            torch.from_numpy(features).float().unsqueeze(0),
                            torch.from_numpy(visual).float().unsqueeze(0),
                        )
                        values = np.asarray(output.cpu(), dtype=np.float32)
                        if values.shape != (len(visual),):
                            raise ActiveSpeakerError("LR-ASD produced invalid scores")
                        score_sum[frame_offset : frame_offset + len(visual)] += values
                        frame_offset += len(visual)
                    if frame_offset != frame_count:
                        raise ActiveSpeakerError("face tracklet frame count changed while scoring")
        raw = score_sum / len(self._DURATIONS_SECONDS)
        if not np.all(np.isfinite(raw)):
            raise ActiveSpeakerError("LR-ASD produced invalid scores")
        return tuple(float(value) for value in smooth_scores(raw))

    def score_window(
        self,
        processing_wav: Path,
        tracklet: FaceTracklet,
        start_seconds: float,
        end_seconds: float,
        cancellation=None,
    ) -> Tuple[float, ...]:
        if not tracklet.observations:
            raise ActiveSpeakerError("tracklet has no visual observations")
        tracklet_start = tracklet.observations[0].time_seconds
        tracklet_end = tracklet_start + _visual_frame_count(tracklet.mouth_video_path) / 25
        start = max(float(start_seconds), tracklet_start)
        end = min(float(end_seconds), tracklet_end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ActiveSpeakerError("active-speaker window is outside the tracklet")
        if end - start > 6.01:
            raise ActiveSpeakerError("active-speaker window cannot exceed six seconds")
        if cancellation is not None and cancellation.is_cancelled():
            raise ActiveSpeakerError("Active-speaker scoring was cancelled")

        first_frame = max(0, round((start - tracklet_start) * 25))
        frame_count = max(1, round((end - start) * 25))
        visual = read_visual_window(tracklet.mouth_video_path, first_frame, frame_count)
        start_sample = round(start * 16_000)
        sample_count = len(visual) * 640
        try:
            with sf.SoundFile(processing_wav) as source:
                if source.samplerate != 16_000 or source.channels != 1:
                    raise ActiveSpeakerError("processing audio must be 16 kHz mono")
                source.seek(min(start_sample, len(source)))
                audio = source.read(sample_count, dtype="int16", always_2d=False)
        except (OSError, RuntimeError) as error:
            raise ActiveSpeakerError(f"could not read processing audio: {processing_wav}") from error
        if len(audio) < sample_count:
            audio = np.pad(audio, (0, sample_count - len(audio)))
        features = aligned_mfcc(audio, 16_000, len(visual))
        with torch.inference_mode():
            output = self._network.scores(
                torch.from_numpy(features).float().unsqueeze(0),
                torch.from_numpy(visual).float().unsqueeze(0),
            )
        scores = np.asarray(output.cpu(), dtype=np.float32)
        if scores.shape != (len(visual),) or not np.all(np.isfinite(scores)):
            raise ActiveSpeakerError("LR-ASD produced invalid window scores")
        return tuple(float(value) for value in smooth_scores(scores))

    def _ensemble_scores(self, audio: np.ndarray, visual: np.ndarray) -> np.ndarray:
        duration_scores = []
        with torch.inference_mode():
            for duration in self._DURATIONS_SECONDS:
                frames_per_chunk = duration * 25
                scores = []
                for start in range(0, len(visual), frames_per_chunk):
                    visual_chunk = visual[start : start + frames_per_chunk]
                    audio_chunk = audio[start * 4 : (start + len(visual_chunk)) * 4]
                    audio_tensor = torch.from_numpy(audio_chunk).float().unsqueeze(0)
                    visual_tensor = torch.from_numpy(visual_chunk).float().unsqueeze(0)
                    output = self._network.scores(audio_tensor, visual_tensor)
                    scores.extend(output.cpu().numpy().tolist())
                duration_scores.append(scores)
        result = np.mean(np.asarray(duration_scores, dtype=np.float32), axis=0)
        if result.shape != (len(visual),) or not np.all(np.isfinite(result)):
            raise ActiveSpeakerError("LR-ASD produced invalid scores")
        return result


def aligned_mfcc(
    audio: Sequence[float],
    sample_rate: int,
    visual_frames: int,
) -> np.ndarray:
    if sample_rate != 16_000:
        raise ValueError("LR-ASD audio must use 16 kHz")
    if visual_frames <= 0:
        raise ValueError("LR-ASD requires at least one visual frame")
    samples = np.asarray(audio)
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise ValueError("LR-ASD audio must be finite mono samples")
    target_rows = visual_frames * 4
    minimum_samples = (target_rows - 1) * 160 + 400
    if len(samples) < minimum_samples:
        samples = np.pad(samples, (0, minimum_samples - len(samples)))
    features = python_speech_features.mfcc(
        samples,
        samplerate=sample_rate,
        numcep=13,
        winlen=0.025,
        winstep=0.010,
    )
    if len(features) < target_rows:
        features = np.pad(features, ((0, target_rows - len(features)), (0, 0)), mode="edge")
    features = np.asarray(features[:target_rows], dtype=np.float32)
    if features.shape != (target_rows, 13) or not np.all(np.isfinite(features)):
        raise ActiveSpeakerError("could not create aligned LR-ASD MFCC features")
    return features


def read_visual_track(path: Path) -> np.ndarray:
    chunks = tuple(iter_visual_track(path, frames_per_chunk=150))
    return np.concatenate(chunks, axis=0)


def read_visual_window(path: Path, first_frame: int, frame_count: int) -> np.ndarray:
    if first_frame < 0 or frame_count <= 0:
        raise ValueError("visual window geometry must be positive")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ActiveSpeakerError(f"could not open face tracklet: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    frames = []
    try:
        while len(frames) < frame_count:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    if not frames:
        raise ActiveSpeakerError("active-speaker window contains no visual frames")
    return np.asarray(frames, dtype=np.float32)


def iter_visual_track(path: Path, *, frames_per_chunk: int):
    if frames_per_chunk <= 0:
        raise ValueError("visual chunk size must be positive")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ActiveSpeakerError(f"could not open face tracklet: {path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA))
            if len(frames) == frames_per_chunk:
                yield np.asarray(frames, dtype=np.float32)
                frames = []
    finally:
        capture.release()
    if frames:
        yield np.asarray(frames, dtype=np.float32)


def _visual_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ActiveSpeakerError(f"could not open face tracklet: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if frame_count <= 0:
        raise ActiveSpeakerError(f"face tracklet contains no frames: {path}")
    return frame_count


def smooth_scores(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("active-speaker scores must be a finite non-empty vector")
    return np.asarray(
        [
            float(np.mean(values[max(index - 2, 0) : min(index + 3, len(values))]))
            for index in range(len(values))
        ],
        dtype=np.float32,
    )
