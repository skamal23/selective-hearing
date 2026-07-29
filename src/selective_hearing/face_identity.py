from __future__ import annotations

import bisect
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .domain import FaceBox, FaceObservation, FaceTracklet, SpeakerTrack

ProgressCallback = Callable[[float, str], None]
FacePropagator = Callable[
    [np.ndarray, np.ndarray, "FaceDetection"], Optional["FaceDetection"]
]


@dataclass(frozen=True)
class FaceDetection:
    box: FaceBox
    landmarks: Tuple[Tuple[float, float], ...]
    confidence: float

    def __post_init__(self) -> None:
        if len(self.landmarks) != 5:
            raise ValueError("YuNet face detection requires five landmarks")
        if any(
            not math.isfinite(value) or value < 0 or value > 1
            for point in self.landmarks
            for value in point
        ):
            raise ValueError("face landmarks must be finite normalized coordinates")
        if not math.isfinite(self.confidence) or self.confidence < 0 or self.confidence > 1:
            raise ValueError("face confidence must be finite and between zero and one")

    @classmethod
    def from_yunet(cls, row: np.ndarray, width: int, height: int) -> "FaceDetection":
        values = np.asarray(row, dtype=np.float32).reshape(-1)
        if values.size != 15 or width <= 0 or height <= 0:
            raise ValueError("invalid YuNet detection")
        left = min(max(float(values[0]), 0.0), float(width))
        top = min(max(float(values[1]), 0.0), float(height))
        right = min(max(float(values[0] + values[2]), 0.0), float(width))
        bottom = min(max(float(values[1] + values[3]), 0.0), float(height))
        if right <= left or bottom <= top:
            raise ValueError("YuNet produced an empty face box")
        landmarks = tuple(
            (
                min(max(float(values[index]) / width, 0.0), 1.0),
                min(max(float(values[index + 1]) / height, 0.0), 1.0),
            )
            for index in range(4, 14, 2)
        )
        return cls(
            box=FaceBox(left / width, top / height, (right - left) / width, (bottom - top) / height),
            landmarks=landmarks,
            confidence=float(values[14]),
        )

    def as_yunet_row(self, width: int, height: int) -> np.ndarray:
        values = [
            self.box.x * width,
            self.box.y * height,
            self.box.width * width,
            self.box.height * height,
        ]
        for x, y in self.landmarks:
            values.extend((x * width, y * height))
        values.append(self.confidence)
        return np.asarray(values, dtype=np.float32)


@dataclass(frozen=True)
class FaceCandidate:
    detection: FaceDetection
    embedding: Tuple[float, ...]

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) for value in self.embedding):
            raise ValueError("face embedding must be finite")
        if self.embedding and np.linalg.norm(self.embedding) <= 1e-12:
            raise ValueError("face embedding must not be zero")


def scale_yunet_detection(
    detection: np.ndarray,
    *,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    values = np.asarray(detection, dtype=np.float32).reshape(-1).copy()
    if values.size != 15:
        raise ValueError("YuNet detections must contain 15 values")
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("detection scales must be positive")
    values[[0, 2, 4, 6, 8, 10, 12]] *= scale_x
    values[[1, 3, 5, 7, 9, 11, 13]] *= scale_y
    return values


class FaceDetector:
    def __init__(
        self,
        model_path: Path,
        *,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        top_k: int = 50,
        max_dimension: int = 960,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"YuNet model does not exist: {model_path}")
        if max_dimension <= 0:
            raise ValueError("maximum detector dimension must be positive")
        self.max_dimension = max_dimension
        self._detector = cv2.FaceDetectorYN_create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect(self, frame: np.ndarray) -> Tuple[FaceDetection, ...]:
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("face detector requires a non-empty frame")
        resize_scale = min(1.0, self.max_dimension / max(width, height))
        if resize_scale < 1.0:
            detector_width = max(1, round(width * resize_scale))
            detector_height = max(1, round(height * resize_scale))
            detector_frame = cv2.resize(
                frame,
                (detector_width, detector_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            detector_frame = frame
            detector_height, detector_width = height, width
        self._detector.setInputSize((detector_width, detector_height))
        _, raw_detections = self._detector.detect(detector_frame)
        if raw_detections is None:
            return ()
        scale_x = width / detector_width
        scale_y = height / detector_height
        detections = []
        for raw in raw_detections:
            scaled = scale_yunet_detection(raw, scale_x=scale_x, scale_y=scale_y)
            try:
                detections.append(FaceDetection.from_yunet(scaled, width, height))
            except ValueError:
                continue
        return tuple(detections)


class FaceEmbedder:
    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"SFace model does not exist: {model_path}")
        self._recognizer = cv2.FaceRecognizerSF_create(str(model_path), "")

    def embed(self, frame: np.ndarray, detection: FaceDetection) -> np.ndarray:
        height, width = frame.shape[:2]
        aligned = self._recognizer.alignCrop(
            frame,
            detection.as_yunet_row(width, height),
        )
        feature = np.asarray(self._recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature))
        if not np.all(np.isfinite(feature)) or norm <= 1e-12:
            raise RuntimeError("SFace produced an invalid embedding")
        return feature / norm


class AdaptiveFaceScanner:
    def __init__(
        self,
        detector: FaceDetector,
        *,
        detection_interval: int = 3,
        propagator: FacePropagator = None,
    ) -> None:
        if detection_interval < 1:
            raise ValueError("face detection interval must be positive")
        self.detector = detector
        self.detection_interval = detection_interval
        self.propagator = propagator or propagate_face_detection
        self._previous_gray: Optional[np.ndarray] = None
        self._detections: Tuple[FaceDetection, ...] = ()
        self._scene_index: Optional[int] = None
        self.last_was_detection = False

    def scan(
        self,
        frame_index: int,
        scene_index: int,
        frame: np.ndarray,
    ) -> Tuple[FaceDetection, ...]:
        if frame_index < 0 or scene_index < 0:
            raise ValueError("frame and scene indexes must be non-negative")
        gray = _gray_frame(frame)
        scene_changed = self._scene_index is None or scene_index != self._scene_index
        keyframe = frame_index % self.detection_interval == 0
        must_detect = (
            scene_changed
            or keyframe
            or (
                self._previous_gray is not None
                and self._previous_gray.shape != gray.shape
            )
        )
        if must_detect:
            detections = self.detector.detect(frame)
            used_detection = True
        elif not self._detections or self._previous_gray is None:
            detections = ()
            used_detection = False
        else:
            propagated = tuple(
                self.propagator(self._previous_gray, gray, detection)
                for detection in self._detections
            )
            if any(item is None for item in propagated):
                detections = self.detector.detect(frame)
                used_detection = True
            else:
                detections = tuple(item for item in propagated if item is not None)
                used_detection = False
        self._previous_gray = gray
        self._detections = tuple(detections)
        self._scene_index = scene_index
        self.last_was_detection = used_detection
        return self._detections

    def redetect(self, frame: np.ndarray) -> Tuple[FaceDetection, ...]:
        self._detections = tuple(self.detector.detect(frame))
        self.last_was_detection = True
        return self._detections


def propagate_face_detection(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    detection: FaceDetection,
) -> Optional[FaceDetection]:
    if previous_gray.shape != current_gray.shape or previous_gray.ndim != 2:
        return None
    height, width = previous_gray.shape
    if width <= 0 or height <= 0:
        return None
    previous_points = np.asarray(
        [(x * width, y * height) for x, y in detection.landmarks],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        previous_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
    )
    if next_points is None or forward_status is None:
        return None
    reverse_points, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
        current_gray,
        previous_gray,
        next_points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
    )
    if reverse_points is None or reverse_status is None:
        return None
    valid = (forward_status.reshape(-1) > 0) & (reverse_status.reshape(-1) > 0)
    errors = np.linalg.norm(
        reverse_points.reshape(-1, 2) - previous_points.reshape(-1, 2),
        axis=1,
    )
    valid &= np.isfinite(errors) & (errors <= 3.0)
    if int(np.count_nonzero(valid)) < 3 or float(np.median(errors[valid])) > 1.5:
        return None
    source = previous_points.reshape(-1, 2)[valid]
    destination = next_points.reshape(-1, 2)[valid]
    affine, inliers = cv2.estimateAffinePartial2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=100,
        confidence=0.99,
        refineIters=10,
    )
    if affine is None or inliers is None or int(np.count_nonzero(inliers)) < 3:
        return None
    scale = math.hypot(float(affine[0, 0]), float(affine[0, 1]))
    translation = math.hypot(float(affine[0, 2]), float(affine[1, 2]))
    if not 0.75 <= scale <= 1.33 or translation > max(width, height) * 0.15:
        return None

    landmarks = _transform_points(previous_points.reshape(-1, 2), affine)
    left = detection.box.x * width
    top = detection.box.y * height
    right = (detection.box.x + detection.box.width) * width
    bottom = (detection.box.y + detection.box.height) * height
    corners = _transform_points(
        np.asarray(
            [(left, top), (right, top), (right, bottom), (left, bottom)],
            dtype=np.float32,
        ),
        affine,
    )
    box_left = max(float(np.min(corners[:, 0])), 0.0)
    box_top = max(float(np.min(corners[:, 1])), 0.0)
    box_right = min(float(np.max(corners[:, 0])), float(width))
    box_bottom = min(float(np.max(corners[:, 1])), float(height))
    if box_right <= box_left or box_bottom <= box_top:
        return None
    normalized_landmarks = tuple(
        (
            min(max(float(point[0]) / width, 0.0), 1.0),
            min(max(float(point[1]) / height, 0.0), 1.0),
        )
        for point in landmarks
    )
    return FaceDetection(
        FaceBox(
            box_left / width,
            box_top / height,
            (box_right - box_left) / width,
            (box_bottom - box_top) / height,
        ),
        normalized_landmarks,
        max(detection.confidence * 0.98, 0.0),
    )


def proxy_dimensions(width: int, height: int, max_dimension: int = 960) -> Tuple[int, int]:
    if width <= 0 or height <= 0 or max_dimension < 2:
        raise ValueError("proxy dimensions must be positive")
    scale = min(1.0, max_dimension / max(width, height))
    scaled_width = max(2, int(width * scale) // 2 * 2)
    scaled_height = max(2, int(height * scale) // 2 * 2)
    return scaled_width, scaled_height


def _gray_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    raise ValueError("face scanner requires a grayscale or BGR frame")


def _transform_points(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack(
        (np.asarray(points, dtype=np.float32), np.ones(len(points), dtype=np.float32))
    )
    return homogeneous @ np.asarray(affine, dtype=np.float32).T


@dataclass
class _ActiveTracklet:
    tracklet_id: str
    scene_index: int
    video_path: Path
    thumbnail_path: Path
    writer: cv2.VideoWriter
    last_box: FaceBox
    anchor: np.ndarray
    centroid: np.ndarray
    embedding_sum: np.ndarray
    embedding_count: int = 0
    observations: List[FaceObservation] = field(default_factory=list)
    missing_frames: int = 0
    pending_neutral_frames: int = 0
    best_quality: float = 0.0
    best_crop: Optional[np.ndarray] = None
    quality_embeddings: List[Tuple[float, int, np.ndarray]] = field(
        default_factory=list
    )


class TrackletBuilder:
    def __init__(
        self,
        output_dir: Path,
        *,
        frame_rate: float = 25.0,
        max_missing_frames: int = 5,
        max_center_distance: float = 0.35,
        min_appearance_similarity: float = 0.363,
        min_observations: int = 1,
    ) -> None:
        if frame_rate <= 0 or max_missing_frames < 0 or min_observations < 1:
            raise ValueError("invalid tracklet builder configuration")
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_rate = frame_rate
        self.max_missing_frames = max_missing_frames
        self.max_center_distance = max_center_distance
        self.min_appearance_similarity = min_appearance_similarity
        self.min_observations = min_observations
        self._active: Dict[str, _ActiveTracklet] = {}
        self._finished: List[FaceTracklet] = []
        self._next_id = 1
        self._scene_index: Optional[int] = None
        self._last_frame_index = -1
        self._neutral = np.full((224, 224, 3), 110, dtype=np.uint8)

    def update(
        self,
        frame_index: int,
        scene_index: int,
        frame: np.ndarray,
        candidates: Sequence[FaceCandidate],
    ) -> Tuple[Tuple[int, str], ...]:
        if frame_index <= self._last_frame_index:
            raise ValueError("tracklet frames must be processed in increasing order")
        if scene_index < 0:
            raise ValueError("scene index must be non-negative")
        self._last_frame_index = frame_index
        if self._scene_index is not None and scene_index != self._scene_index:
            self._finish_all_active()
        self._scene_index = scene_index

        track_ids = tuple(self._active)
        assignments = self._assign(track_ids, candidates)
        matched_tracks = {track_id for track_id, _ in assignments}
        matched_candidates = {index for _, index in assignments}
        result = []

        for track_id, candidate_index in assignments:
            candidate = candidates[candidate_index]
            self._observe(self._active[track_id], frame_index, frame, candidate)
            result.append((candidate_index, track_id))

        for track_id in track_ids:
            if track_id in matched_tracks:
                continue
            track = self._active.get(track_id)
            if track is None:
                continue
            track.missing_frames += 1
            track.pending_neutral_frames += 1
            if track.missing_frames > self.max_missing_frames:
                track.pending_neutral_frames = 0
                self._finish_tracklet(track_id)

        for candidate_index, candidate in enumerate(candidates):
            if candidate_index in matched_candidates:
                continue
            if not candidate.embedding:
                continue
            track = self._start_tracklet(scene_index, frame_index, frame, candidate)
            result.append((candidate_index, track.tracklet_id))

        return tuple(sorted(result))

    def finish(self) -> Tuple[FaceTracklet, ...]:
        self._finish_all_active()
        return tuple(sorted(self._finished, key=lambda item: item.tracklet_id))

    def needs_appearance(self, detections: Sequence[FaceDetection]) -> bool:
        if not detections:
            return False
        tracks = tuple(self._active.values())
        if len(tracks) != len(detections):
            return True
        distances = np.asarray(
            [
                [_center_distance(track.last_box, detection.box) for detection in detections]
                for track in tracks
            ],
            dtype=np.float64,
        )
        rows, columns = linear_sum_assignment(distances)
        if any(
            distances[row, column] > self.max_center_distance * 0.5
            for row, column in zip(rows, columns)
        ):
            return True
        ambiguity_margin = self.max_center_distance * 0.25
        for candidates in tuple(distances) + tuple(distances.T):
            ordered = np.sort(candidates)
            if len(ordered) > 1 and ordered[1] - ordered[0] < ambiguity_margin:
                return True
        return False

    def _assign(
        self,
        track_ids: Sequence[str],
        candidates: Sequence[FaceCandidate],
    ) -> Tuple[Tuple[str, int], ...]:
        if not track_ids or not candidates:
            return ()
        impossible = 1_000_000.0
        costs = np.full((len(track_ids), len(candidates)), impossible, dtype=np.float64)
        for row, track_id in enumerate(track_ids):
            track = self._active[track_id]
            for column, candidate in enumerate(candidates):
                distance = _center_distance(track.last_box, candidate.detection.box)
                if candidate.embedding:
                    similarity = _cosine(track.centroid, candidate.embedding)
                    anchor_similarity = _cosine(track.anchor, candidate.embedding)
                    if (
                        distance <= self.max_center_distance
                        and similarity >= self.min_appearance_similarity
                        and anchor_similarity >= self.min_appearance_similarity
                    ):
                        costs[row, column] = (
                            distance / self.max_center_distance + (1 - similarity)
                        )
                elif distance <= self.max_center_distance * 0.5:
                    costs[row, column] = distance / self.max_center_distance
        rows, columns = linear_sum_assignment(costs)
        return tuple(
            (track_ids[row], int(column))
            for row, column in zip(rows, columns)
            if costs[row, column] < impossible
        )

    def _start_tracklet(
        self,
        scene_index: int,
        frame_index: int,
        frame: np.ndarray,
        candidate: FaceCandidate,
    ) -> _ActiveTracklet:
        tracklet_id = f"tracklet-{self._next_id:04d}"
        self._next_id += 1
        video_path = self.output_dir / f"{tracklet_id}-face.mp4"
        thumbnail_path = self.output_dir / f"{tracklet_id}-thumbnail.jpg"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.frame_rate,
            (224, 224),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create tracklet video: {video_path}")
        embedding = _normalized(candidate.embedding)
        track = _ActiveTracklet(
            tracklet_id=tracklet_id,
            scene_index=scene_index,
            video_path=video_path,
            thumbnail_path=thumbnail_path,
            writer=writer,
            last_box=candidate.detection.box,
            anchor=embedding.copy(),
            centroid=embedding,
            embedding_sum=np.zeros_like(embedding),
        )
        self._active[tracklet_id] = track
        self._observe(track, frame_index, frame, candidate)
        return track

    def _observe(
        self,
        track: _ActiveTracklet,
        frame_index: int,
        frame: np.ndarray,
        candidate: FaceCandidate,
    ) -> None:
        for _ in range(track.pending_neutral_frames):
            track.writer.write(self._neutral)
        track.pending_neutral_frames = 0
        crop = _crop_face(frame, candidate.detection.box)
        track.writer.write(crop)
        track.last_box = candidate.detection.box
        track.missing_frames = 0
        track.observations.append(
            FaceObservation(frame_index / self.frame_rate, candidate.detection.box)
        )
        quality = _face_quality(crop, candidate.detection)
        if candidate.embedding:
            embedding = _normalized(candidate.embedding)
            track.embedding_sum += embedding
            track.embedding_count += 1
            track.centroid = _normalized(track.embedding_sum / track.embedding_count)
            track.quality_embeddings.append((quality, frame_index, embedding.copy()))
            track.quality_embeddings.sort(key=lambda item: (-item[0], item[1]))
            del track.quality_embeddings[32:]
        if track.best_crop is None or quality > track.best_quality:
            track.best_quality = quality
            track.best_crop = crop.copy()

    def _finish_all_active(self) -> None:
        for track_id in tuple(self._active):
            self._active[track_id].pending_neutral_frames = 0
            self._finish_tracklet(track_id)

    def _finish_tracklet(self, track_id: str) -> None:
        track = self._active.pop(track_id)
        track.writer.release()
        if len(track.observations) < self.min_observations:
            track.video_path.unlink(missing_ok=True)
            track.thumbnail_path.unlink(missing_ok=True)
            return
        if track.best_crop is None or not cv2.imwrite(str(track.thumbnail_path), track.best_crop):
            track.video_path.unlink(missing_ok=True)
            raise RuntimeError(f"Could not create tracklet thumbnail: {track.thumbnail_path}")
        representative = _quality_embedding_medoid(track.quality_embeddings)
        self._finished.append(
            FaceTracklet(
                tracklet_id=track.tracklet_id,
                scene_index=track.scene_index,
                observations=tuple(track.observations),
                mouth_video_path=track.video_path,
                representative_embedding=tuple(float(value) for value in representative),
                thumbnail_path=track.thumbnail_path,
                quality_score=track.best_quality,
            )
        )


def build_face_tracklets(
    video_path: Path,
    output_dir: Path,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    progress: Optional[ProgressCallback] = None,
) -> Tuple[FaceTracklet, ...]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    proxy = output_dir / ".faces-25fps.mp4"
    _make_proxy(video_path, proxy)
    scene_starts = _scene_start_frames(proxy)
    scene_start_set = frozenset(scene_starts)
    capture = cv2.VideoCapture(str(proxy))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        proxy.unlink(missing_ok=True)
        raise RuntimeError("Could not decode video frames")
    builder = TrackletBuilder(output_dir, min_observations=13)
    scanner = AdaptiveFaceScanner(detector)
    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            scene_index = max(0, bisect.bisect_right(scene_starts, frame_index) - 1)
            detections = scanner.scan(frame_index, scene_index, frame)
            use_appearance = (
                frame_index % 6 == 0
                or frame_index in scene_start_set
                or builder.needs_appearance(detections)
            )
            if use_appearance and not scanner.last_was_detection:
                detections = scanner.redetect(frame)
            candidates = [
                FaceCandidate(
                    detection,
                    ()
                    if not use_appearance
                    else tuple(float(x) for x in embedder.embed(frame, detection)),
                )
                for detection in detections
            ]
            builder.update(frame_index, scene_index, frame, candidates)
            frame_index += 1
            if progress and (frame_index == frame_count or frame_index % 10 == 0):
                progress(min(frame_index / frame_count, 1.0), "Finding persistent faces")
        tracklets = builder.finish()
    finally:
        capture.release()
        proxy.unlink(missing_ok=True)
    if not tracklets:
        raise RuntimeError("No stable faces were found in this video")
    return tracklets


def merge_tracklets(
    tracklets: Sequence[FaceTracklet],
    *,
    similarity_threshold: float = 0.363,
) -> Tuple[SpeakerTrack, ...]:
    if not -1 <= similarity_threshold <= 1:
        raise ValueError("identity similarity threshold must be between -1 and 1")
    if len({item.tracklet_id for item in tracklets}) != len(tracklets):
        raise ValueError("tracklet IDs must be unique")
    if any(not item.observations for item in tracklets):
        raise ValueError("persistent identity requires observed tracklets")

    clusters: List[Tuple[FaceTracklet, ...]] = [(item,) for item in tracklets]
    while True:
        best_pair: Optional[Tuple[int, int]] = None
        best_similarity = similarity_threshold
        for first_index in range(len(clusters)):
            for second_index in range(first_index + 1, len(clusters)):
                first = clusters[first_index]
                second = clusters[second_index]
                if _clusters_contradict(first, second):
                    continue
                similarity = _complete_link_similarity(first, second)
                if similarity >= best_similarity:
                    best_similarity = similarity
                    best_pair = (first_index, second_index)
        if best_pair is None:
            break
        first_index, second_index = best_pair
        merged = clusters[first_index] + clusters[second_index]
        clusters = [
            cluster
            for index, cluster in enumerate(clusters)
            if index not in (first_index, second_index)
        ]
        clusters.append(merged)

    clusters.sort(key=_cluster_sort_key)
    people = []
    for index, cluster in enumerate(clusters, start=1):
        ordered = tuple(sorted(cluster, key=_tracklet_sort_key))
        representative = _cluster_medoid(ordered)
        observations = tuple(
            sorted(
                (observation for item in ordered for observation in item.observations),
                key=lambda observation: observation.time_seconds,
            )
        )
        pair_similarities = [
            _cosine(first.representative_embedding, second.representative_embedding)
            for first_index, first in enumerate(ordered)
            for second in ordered[first_index + 1 :]
        ]
        confidence = min(pair_similarities) if pair_similarities else 1.0
        people.append(
            SpeakerTrack(
                speaker_id=f"person-{index:04d}",
                observations=observations,
                mouth_video_path=representative.mouth_video_path,
                tracklet_ids=tuple(item.tracklet_id for item in ordered),
                thumbnail_path=representative.thumbnail_path,
                voice_status="unavailable",
                identity_confidence=min(max(confidence, 0.0), 1.0),
            )
        )
    return tuple(people)


def _clusters_contradict(
    first: Sequence[FaceTracklet],
    second: Sequence[FaceTracklet],
) -> bool:
    return any(_tracklets_overlap(a, b) for a in first for b in second)


def _tracklets_overlap(first: FaceTracklet, second: FaceTracklet) -> bool:
    first_start = first.observations[0].time_seconds
    first_end = first.observations[-1].time_seconds
    second_start = second.observations[0].time_seconds
    second_end = second.observations[-1].time_seconds
    return max(first_start, second_start) <= min(first_end, second_end)


def _complete_link_similarity(
    first: Sequence[FaceTracklet],
    second: Sequence[FaceTracklet],
) -> float:
    similarities = [
        _cosine(a.representative_embedding, b.representative_embedding)
        for a in first
        for b in second
    ]
    return min(similarities, default=-1.0)


def _cluster_medoid(cluster: Sequence[FaceTracklet]) -> FaceTracklet:
    def rank(candidate: FaceTracklet) -> Tuple[float, float, str]:
        similarities = [
            _cosine(candidate.representative_embedding, other.representative_embedding)
            for other in cluster
            if other is not candidate
        ]
        centrality = sum(similarities) / len(similarities) if similarities else 1.0
        return centrality, candidate.quality_score, candidate.tracklet_id

    return max(cluster, key=rank)


def _tracklet_sort_key(tracklet: FaceTracklet) -> Tuple[float, str]:
    return tracklet.observations[0].time_seconds, tracklet.tracklet_id


def _cluster_sort_key(cluster: Sequence[FaceTracklet]) -> Tuple[float, str]:
    return min(_tracklet_sort_key(item) for item in cluster)


def _make_proxy(video_path: Path, output_path: Path) -> None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    proxy_width, proxy_height = proxy_dimensions(width, height)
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
            f"scale={proxy_width}:{proxy_height}:flags=fast_bilinear,fps=25",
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


def _scene_start_frames(video_path: Path) -> Tuple[int, ...]:
    from scenedetect import ContentDetector, detect

    scenes = detect(str(video_path), ContentDetector())
    starts = tuple(sorted({round(start.get_seconds() * 25) for start, _ in scenes}))
    return starts or (0,)


def _center_distance(first: FaceBox, second: FaceBox) -> float:
    first_center = (first.x + first.width / 2, first.y + first.height / 2)
    second_center = (second.x + second.width / 2, second.y + second.height / 2)
    return math.dist(first_center, second_center)


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    if a.shape != b.shape:
        return -1.0
    return float(np.dot(_normalized(a), _normalized(b)))


def _normalized(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if not np.all(np.isfinite(array)) or norm <= 1e-12:
        raise ValueError("embedding must be finite and non-zero")
    return array / norm


def _quality_embedding_medoid(
    samples: Sequence[Tuple[float, int, np.ndarray]],
) -> np.ndarray:
    if not samples:
        raise ValueError("tracklet requires at least one face embedding")
    quality_floor = max(item[0] for item in samples) * 0.5
    representative_samples = tuple(
        item for item in samples if item[0] >= quality_floor
    )

    def rank(sample: Tuple[float, int, np.ndarray]) -> Tuple[float, float, int]:
        quality, frame_index, embedding = sample
        similarities = [
            _cosine(embedding, other_embedding)
            for _, _, other_embedding in representative_samples
            if other_embedding is not embedding
        ]
        centrality = sum(similarities) / len(similarities) if similarities else 1.0
        return centrality, quality, -frame_index

    return _normalized(max(representative_samples, key=rank)[2])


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


def _face_quality(crop: np.ndarray, detection: FaceDetection) -> float:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    left_eye, right_eye, nose, left_mouth, right_mouth = detection.landmarks
    eye_width = abs(right_eye[0] - left_eye[0])
    mouth_width = abs(right_mouth[0] - left_mouth[0])
    symmetry = 1.0 - min(abs(nose[0] - (left_eye[0] + right_eye[0]) / 2) * 5, 1.0)
    geometry = max(eye_width + mouth_width, 1e-3) * max(symmetry, 0.1)
    area = detection.box.width * detection.box.height
    return max(area * geometry * math.log1p(max(sharpness, 0.0)), 0.0)
