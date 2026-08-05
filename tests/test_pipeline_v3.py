from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

import selective_hearing.pipeline as pipeline_module
import selective_hearing.recovery as recovery_module
from selective_hearing.association import AssociationConfig
from selective_hearing.diarization import Diarization, DiarizationError, DiarizedSegment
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


def test_diarization_pipeline_recovers_from_automatic_speaker_undercount(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _UndercountingDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_TimelineScorer(),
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

    assert diarizer.speaker_counts == [None, 2]
    assert [item.audio_speaker_id for item in project.speakers] == ["S1", "S2"]
    assert [item.track_id for item in project.audio_tracks] == [
        "original",
        "focus-person-0001",
        "focus-person-0002",
    ]
    cached = prepare_video(sample_video, tmp_path / "projects", components=components)
    assert cached.root == project.root
    assert diarizer.speaker_counts == [None, 2]


def test_diarization_pipeline_keeps_stronger_automatic_result(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _UnhelpfulRetryDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_TimelineScorer(),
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

    assert diarizer.speaker_counts == [None, 2]
    assert len([person for person in project.speakers if person.voice_status == "ready"]) == 1
    assert len(project.audio_tracks) == 2


def test_diarization_pipeline_tolerates_optional_retry_failure(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _FailingRetryDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_TimelineScorer(),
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

    assert diarizer.speaker_counts == [None, 2]
    assert len([person for person in project.speakers if person.voice_status == "ready"]) == 1
    assert project.diarization_path is not None


def test_diarization_candidates_receive_equal_association_budget(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _EquivalentRetryDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_TimelineScorer(),
        overlap_extractor=None,
        association_config=AssociationConfig(
            maximum_windows_per_pair=2,
            minimum_window_seconds=0.1,
            minimum_evidence_seconds=0.15,
        ),
        enrollment_minimum_seconds=0.15,
        model_hashes=(("fake", "ab" * 32),),
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)
    payload = json.loads(project.diarization_path.read_text(encoding="utf-8"))

    assert diarizer.speaker_counts == [None, 2]
    assert payload["speakers"] == ["S1"]


def test_diarization_pipeline_ignores_optional_retry_scoring_failure(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    diarizer = _UndercountingDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_RetryWindowFailingScorer(),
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

    assert diarizer.speaker_counts == [None, 2]
    assert len([person for person in project.speakers if person.voice_status == "ready"]) == 1


def test_diarization_pipeline_does_no_association_work_without_eligible_faces(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    scorer = _RecordingScorer()
    components = DiarizationPipelineComponents(
        tracker=_ShortFacesTracker(),
        merger=merge_tracklets,
        diarizer=_Diarizer(),
        active_scorer=scorer,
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

    assert scorer.calls == 0
    assert all(person.voice_status == "unavailable" for person in project.speakers)


def test_pipeline_hash_includes_recovery_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=_Diarizer(),
        active_scorer=_Scorer(),
        overlap_extractor=None,
        model_hashes=(("fake", "ab" * 32),),
    )
    before = pipeline_module._pipeline_implementation_hash_v3(components)

    monkeypatch.setattr(
        pipeline_module,
        "candidate_quality",
        lambda diarization, associations: None,
    )

    assert pipeline_module._pipeline_implementation_hash_v3(components) != before


def test_pipeline_hash_includes_private_recovery_policy_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=_Diarizer(),
        active_scorer=_Scorer(),
        overlap_extractor=None,
        model_hashes=(("fake", "ab" * 32),),
    )
    before = pipeline_module._pipeline_implementation_hash_v3(components)

    monkeypatch.setattr(
        recovery_module,
        "_ranked_people",
        lambda people, tracklets, minimum_evidence_seconds: [],
    )

    assert pipeline_module._pipeline_implementation_hash_v3(components) != before


def test_resumed_pipeline_reuses_recovery_association_budget(
    sample_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diarizer = _FragmentedRecoveryDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_TimelineScorer(),
        overlap_extractor=None,
        association_config=AssociationConfig(
            maximum_windows_per_pair=2,
            minimum_window_seconds=0.08,
            minimum_evidence_seconds=0.3,
        ),
        enrollment_minimum_seconds=0.3,
        model_hashes=(("fake", "ab" * 32),),
    )
    original_build_enrollment = pipeline_module.build_enrollment
    monkeypatch.setattr(
        pipeline_module,
        "build_enrollment",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("synthetic interruption after diarization")
        ),
    )

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        prepare_video(sample_video, tmp_path / "projects", components=components)

    monkeypatch.setattr(
        pipeline_module,
        "build_enrollment",
        original_build_enrollment,
    )
    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert diarizer.speaker_counts == [None, 2]
    assert len([person for person in project.speakers if person.voice_status == "ready"]) == 2


def test_resumed_pipeline_falls_back_when_expanded_association_fails(
    sample_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diarizer = _MiddleWindowDiarizer()
    components = DiarizationPipelineComponents(
        tracker=_Tracker(),
        merger=merge_tracklets,
        diarizer=diarizer,
        active_scorer=_MiddleWindowFailingScorer(),
        overlap_extractor=None,
        association_config=AssociationConfig(
            maximum_windows_per_pair=2,
            minimum_window_seconds=0.1,
            minimum_evidence_seconds=0.15,
        ),
        enrollment_minimum_seconds=0.15,
        model_hashes=(("fake", "ab" * 32),),
    )
    original_build_enrollment = pipeline_module.build_enrollment
    monkeypatch.setattr(
        pipeline_module,
        "build_enrollment",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("synthetic interruption after diarization")
        ),
    )

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        prepare_video(sample_video, tmp_path / "projects", components=components)

    monkeypatch.setattr(
        pipeline_module,
        "build_enrollment",
        original_build_enrollment,
    )
    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert diarizer.speaker_counts == [None]
    assert len([person for person in project.speakers if person.voice_status == "ready"]) == 1


class _Diarizer:
    def __init__(self) -> None:
        self.calls = 0

    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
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


class _UndercountingDiarizer:
    def __init__(self) -> None:
        self.speaker_counts = []

    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        self.speaker_counts.append(speaker_count)
        if speaker_count is None:
            return Diarization(
                duration_seconds,
                ("S1",),
                (DiarizedSegment("S1", 0.0, duration_seconds),),
                "fake",
                "1",
                0.01,
            )
        assert speaker_count == 2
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


class _UnhelpfulRetryDiarizer(_UndercountingDiarizer):
    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        if speaker_count is None:
            return super().diarize(
                path,
                duration_seconds,
                speaker_count=speaker_count,
                cancellation=cancellation,
            )
        self.speaker_counts.append(speaker_count)
        return Diarization(
            duration_seconds,
            ("S1", "S2"),
            (
                DiarizedSegment("S1", 0.0, duration_seconds),
                DiarizedSegment("S2", 0.0, duration_seconds),
            ),
            "fake",
            "1",
            0.01,
        )


class _FailingRetryDiarizer(_UndercountingDiarizer):
    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        if speaker_count is None:
            return super().diarize(
                path,
                duration_seconds,
                speaker_count=speaker_count,
                cancellation=cancellation,
            )
        self.speaker_counts.append(speaker_count)
        raise DiarizationError("synthetic retry failure")


class _EquivalentRetryDiarizer(_UndercountingDiarizer):
    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        self.speaker_counts.append(speaker_count)
        speech = (
            DiarizedSegment("S1", 0.0, 0.2),
            DiarizedSegment("S1", 0.25, 0.45),
            DiarizedSegment("S1", 0.5, 0.7),
            DiarizedSegment("S1", 0.75, min(duration_seconds, 0.95)),
        )
        if speaker_count is None:
            return Diarization(
                duration_seconds,
                ("S1",),
                speech,
                "fake",
                "1",
                0.01,
            )
        return Diarization(
            duration_seconds,
            ("S1", "S2"),
            speech
            + (
                DiarizedSegment("S2", 0.2, 0.25),
                DiarizedSegment("S2", 0.45, 0.5),
                DiarizedSegment("S2", 0.7, 0.75),
            ),
            "fake",
            "1",
            0.01,
        )


class _FragmentedRecoveryDiarizer(_UndercountingDiarizer):
    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        self.speaker_counts.append(speaker_count)
        if speaker_count is None:
            return Diarization(
                duration_seconds,
                ("S1",),
                (DiarizedSegment("S1", 0.0, 0.46),),
                "fake",
                "1",
                0.01,
            )
        return Diarization(
            duration_seconds,
            ("S1", "S2"),
            (
                DiarizedSegment("S1", 0.0, 0.1),
                DiarizedSegment("S1", 0.12, 0.22),
                DiarizedSegment("S1", 0.24, 0.34),
                DiarizedSegment("S1", 0.36, 0.46),
                DiarizedSegment("S2", 0.54, 0.64),
                DiarizedSegment("S2", 0.66, 0.76),
                DiarizedSegment("S2", 0.78, 0.88),
                DiarizedSegment("S2", 0.9, min(duration_seconds, 1.0)),
            ),
            "fake",
            "1",
            0.01,
        )


class _MiddleWindowDiarizer(_UndercountingDiarizer):
    def diarize(self, path, duration_seconds, speaker_count=None, cancellation=None):
        self.speaker_counts.append(speaker_count)
        return Diarization(
            duration_seconds,
            ("S1",),
            (
                DiarizedSegment("S1", 0.0, 0.2),
                DiarizedSegment("S1", 0.4, 0.6),
                DiarizedSegment("S1", 0.8, min(duration_seconds, 1.0)),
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


class _TimelineScorer:
    def score_window(self, audio, tracklet, start, end, cancellation=None):
        count = max(1, round((end - start) * 25))
        values = []
        for index in range(count):
            time_seconds = start + (index + 0.5) * (end - start) / count
            speaking = (
                tracklet.tracklet_id == "tracklet-1" and time_seconds < 0.5
            ) or (
                tracklet.tracklet_id == "tracklet-2" and time_seconds >= 0.5
            )
            values.append(2.0 if speaking else -2.0)
        return tuple(values)


class _RetryWindowFailingScorer(_TimelineScorer):
    def score_window(self, audio, tracklet, start, end, cancellation=None):
        if start >= 0.5:
            raise RuntimeError("synthetic optional-window failure")
        return super().score_window(audio, tracklet, start, end, cancellation)


class _MiddleWindowFailingScorer:
    def score_window(self, audio, tracklet, start, end, cancellation=None):
        if 0.3 <= start <= 0.6:
            raise RuntimeError("synthetic optional-middle-window failure")
        return (2.0,) * max(1, round((end - start) * 25))


class _RecordingScorer:
    def __init__(self) -> None:
        self.calls = 0

    def score_window(self, audio, tracklet, start, end, cancellation=None):
        self.calls += 1
        return (2.0,) * max(1, round((end - start) * 25))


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


class _ShortFacesTracker:
    def __call__(self, video_path, output_dir, progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for index in range(10):
            mouth = output_dir / f"short-{index}-face.mp4"
            thumbnail = output_dir / f"short-{index}.jpg"
            writer = cv2.VideoWriter(
                str(mouth),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (224, 224),
            )
            for _ in range(3):
                writer.write(np.full((224, 224, 3), 80 + index, dtype=np.uint8))
            writer.release()
            cv2.imwrite(
                str(thumbnail),
                np.full((224, 224, 3), 80 + index, dtype=np.uint8),
            )
            embedding = tuple(1.0 if value == index else 0.0 for value in range(10))
            items.append(
                FaceTracklet(
                    f"short-{index}",
                    0,
                    tuple(
                        FaceObservation(frame / 25, FaceBox(0.05 * index, 0.1, 0.04, 0.04))
                        for frame in range(3)
                    ),
                    mouth,
                    representative_embedding=embedding,
                    thumbnail_path=thumbnail,
                    quality_score=0.1,
                )
            )
        return tuple(items)
