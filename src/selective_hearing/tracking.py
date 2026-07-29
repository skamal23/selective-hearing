from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from .domain import FaceBox, FaceObservation, SpeakerTrack

ProgressCallback = Callable[[float, str], None]


@dataclass
class _TrackedBox:
    speaker_id: str
    box: FaceBox
    missing_frames: int = 0


class BoxTracker:
    def __init__(self, max_missing_frames: int = 30, max_center_distance: float = 0.30):
        self.max_missing_frames = max_missing_frames
        self.max_center_distance = max_center_distance
        self._next_id = 1
        self._tracks: Dict[str, _TrackedBox] = {}

    def update(self, detections: Sequence[FaceBox]) -> List[Tuple[str, FaceBox]]:
        for track in self._tracks.values():
            track.missing_frames += 1

        candidates = []
        for detection_index, detection in enumerate(detections):
            for speaker_id, track in self._tracks.items():
                distance = _center_distance(detection, track.box)
                if distance <= self.max_center_distance:
                    candidates.append((distance, detection_index, speaker_id))
        candidates.sort()

        matched_detections = set()
        matched_tracks = set()
        assignments: Dict[int, str] = {}
        for _, detection_index, speaker_id in candidates:
            if detection_index in matched_detections or speaker_id in matched_tracks:
                continue
            matched_detections.add(detection_index)
            matched_tracks.add(speaker_id)
            assignments[detection_index] = speaker_id

        results = []
        for index, detection in enumerate(detections):
            speaker_id = assignments.get(index)
            if speaker_id is None:
                speaker_id = f"speaker-{self._next_id}"
                self._next_id += 1
                self._tracks[speaker_id] = _TrackedBox(speaker_id, detection)
            else:
                track = self._tracks[speaker_id]
                track.box = detection
                track.missing_frames = 0
            results.append((speaker_id, detection))

        expired = [
            speaker_id
            for speaker_id, track in self._tracks.items()
            if track.missing_frames > self.max_missing_frames
        ]
        for speaker_id in expired:
            del self._tracks[speaker_id]
        return results


def _center_distance(first: FaceBox, second: FaceBox) -> float:
    first_center = (first.x + first.width / 2, first.y + first.height / 2)
    second_center = (second.x + second.width / 2, second.y + second.height / 2)
    return math.dist(first_center, second_center)


def track_speakers(
    video_path: Path,
    output_dir: Path,
    model_path: Path,
    progress: ProgressCallback | None = None,
) -> Tuple[SpeakerTrack, ...]:
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as error:
        raise RuntimeError(
            "The legacy MediaPipe tracker is not installed; use the production YuNet tracker"
        ) from error
    output_dir.mkdir(parents=True, exist_ok=True)
    proxy = output_dir / ".tracking-25fps.mp4"
    _run_ffmpeg_proxy(video_path, proxy)

    capture = cv2.VideoCapture(str(proxy))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError("Could not decode video frames")

    tracker = BoxTracker()
    observations: Dict[str, List[FaceObservation]] = {}
    writers: Dict[str, cv2.VideoWriter] = {}
    last_crops: Dict[str, np.ndarray] = {}
    neutral = np.full((224, 224, 3), 110, dtype=np.uint8)

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=4,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, frame_index * 40)
                boxes = [_landmarks_to_box(face) for face in result.face_landmarks]
                assignments = tracker.update(boxes)
                for speaker_id, box in assignments:
                    observations.setdefault(speaker_id, []).append(
                        FaceObservation(frame_index / 25.0, box)
                    )
                    last_crops[speaker_id] = _crop_face(frame, box)
                    if speaker_id not in writers:
                        path = output_dir / f"{speaker_id}-face.mp4"
                        writer = cv2.VideoWriter(
                            str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (224, 224)
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Could not create face video: {path}")
                        writers[speaker_id] = writer
                        for _ in range(frame_index):
                            writer.write(neutral)

                for speaker_id, writer in writers.items():
                    writer.write(last_crops.get(speaker_id, neutral))

                frame_index += 1
                if progress and (frame_index == frame_count or frame_index % 10 == 0):
                    progress(min(frame_index / frame_count, 1.0), "Finding and tracking faces")
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()
        proxy.unlink(missing_ok=True)

    tracks = []
    for speaker_id, items in observations.items():
        if len(items) < 13:
            continue
        tracks.append(
            SpeakerTrack(
                speaker_id=speaker_id,
                observations=tuple(items),
                mouth_video_path=(output_dir / f"{speaker_id}-face.mp4").resolve(),
            )
        )
    if not tracks:
        raise RuntimeError("No stable faces were found in this video")
    return tuple(sorted(tracks, key=lambda item: item.speaker_id))


def _run_ffmpeg_proxy(video_path: Path, output_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-an",
            "-vf",
            "fps=25",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
    )


def _landmarks_to_box(landmarks: Iterable[object]) -> FaceBox:
    xs = [min(max(float(point.x), 0.0), 1.0) for point in landmarks]
    ys = [min(max(float(point.y), 0.0), 1.0) for point in landmarks]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    pad_x = (right - left) * 0.2
    pad_y = (bottom - top) * 0.15
    left = max(0.0, left - pad_x)
    right = min(1.0, right + pad_x)
    top = max(0.0, top - pad_y)
    bottom = min(1.0, bottom + pad_y)
    return FaceBox(left, top, right - left, bottom - top)


def _crop_face(frame: np.ndarray, box: FaceBox) -> np.ndarray:
    height, width = frame.shape[:2]
    center_x = (box.x + box.width / 2) * width
    center_y = (box.y + box.height / 2) * height
    size = max(box.width * width, box.height * height)
    half = max(int(size * 0.65), 1)
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT, value=110)
    center_x += half
    center_y += half
    crop = padded[
        int(center_y - half) : int(center_y + half),
        int(center_x - half) : int(center_x + half),
    ]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
