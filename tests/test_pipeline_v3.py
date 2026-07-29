from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from selective_hearing.association import AssociationConfig
from selective_hearing.diarization import Diarization, DiarizedSegment
from selective_hearing.domain import FaceBox, FaceObservation, FaceTracklet
from selective_hearing.face_identity import merge_tracklets
from selective_hearing.pipeline import (
    DiarizationPipelineComponents,
    prepare_video,
)
from selective_hearing.project import load_project


def test_diarization_pipeline_publishes_instant_target_only_tracks(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _Diarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_Scorer(),
        overlap_extractor=None,
        association_config=AssociationConfig(
            maximum_windows_per_pair=2,
            minimum_window_seconds=0.1,
            minimum_evidence_seconds=0.2,
        ),
        enrollment_minimum_seconds=0.2,
        model_hashes=(("fake", "ab" * 32),),
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)
    loaded = load_project(project.root / "manifest.json")

    assert loaded == project
    assert project.version == 3
    assert [item.audio_speaker_id for item in project.speakers] == ["S1", "S2"]
    assert all(item.voice_status == "ready" for item in project.speakers)
    assert [item.track_id for item in project.audio_tracks] == [
        "original",
        "focus-person-0001",
        "focus-person-0002",
    ]
    first, rate = sf.read(project.audio_tracks[1].path, dtype="float32", always_2d=True)
    assert rate == 48_000
    assert np.max(np.abs(first[:18_000])) > 0
    assert np.max(np.abs(first[28_000:])) == 0
    assert project.diarization_path is not None and project.diarization_path.is_file()

    cached = prepare_video(sample_video, tmp_path / "projects", components=components)
    assert cached.root == project.root
    assert diarizer.calls == 1


class _Diarizer:
    def __init__(self) -> None:
        self.calls = 0

    def diarize(self, path, duration_seconds, cancellation=None):
        self.calls += 1
        return Diarization(
            duration_seconds,
            ("S1", "S2"),
            (
                DiarizedSegment("S1", 0.0, 0.45),
                DiarizedSegment("S2", 0.55, duration_seconds),
            ),
            "fake",
            "1",
            0.01,
        )


class _Scorer:
    def score_window(self, audio, tracklet, start, end, cancellation=None):
        voice = "S1" if end <= 0.5 else "S2"
        expected = (tracklet.tracklet_id, voice) in {("tracklet-1", "S1"), ("tracklet-2", "S2")}
        return (2.0 if expected else -2.0,) * max(1, round((end - start) * 25))


class _Tracker:
    def __call__(self, video_path, output_dir, progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for index in (1, 2):
            mouth = output_dir / f"tracklet-{index}-face.mp4"
            thumbnail = output_dir / f"tracklet-{index}.jpg"
            writer = cv2.VideoWriter(str(mouth), cv2.VideoWriter_fourcc(*"mp4v"), 25, (224, 224))
            for _ in range(25):
                writer.write(np.full((224, 224, 3), 80 + index * 20, dtype=np.uint8))
            writer.release()
            cv2.imwrite(str(thumbnail), np.full((224, 224, 3), 80 + index * 20, dtype=np.uint8))
            items.append(
                FaceTracklet(
                    f"tracklet-{index}",
                    0,
                    tuple(
                        FaceObservation(frame / 25, FaceBox(0.1 * index, 0.1, 0.2, 0.3))
                        for frame in range(25)
                    ),
                    mouth,
                    representative_embedding=(1.0, 0.0) if index == 1 else (0.0, 1.0),
                    thumbnail_path=thumbnail,
                    quality_score=1.0,
                )
            )
        if progress:
            progress(1.0, "Tracked fixture faces")
        return tuple(items)
