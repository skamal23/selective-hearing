from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.domain import (
    FaceBox,
    FaceObservation,
    FaceTracklet,
    SpeakerTrack,
    TimeRange,
)
from selective_hearing.enrollment import EnrollmentUnavailableError, VoiceEnrollment
from selective_hearing.face_identity import merge_tracklets
from selective_hearing.pipeline import (
    CancellationToken,
    PipelineBusyError,
    PipelineCancelled,
    PipelineComponents,
    TargetValidationError,
    _embedding_cosine,
    _enrollment_evidence_hash,
    _enrollment_evidence_tracklets,
    _processing_lock,
    _select_enrollment_tracklets,
    _tracklet_hash,
    _validate_target_identity,
    prepare_video,
)
from selective_hearing.project import load_project


def test_prepare_video_v2_publishes_every_person_and_ready_focus_track(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    progress = []
    project = prepare_video(
        sample_video,
        tmp_path / "projects",
        components=_components(),
        progress=lambda value, message: progress.append((value, message)),
    )
    loaded = load_project(project.root / "manifest.json")

    assert loaded == project
    assert project.version == 2
    assert len(project.tracklets) == 4
    assert len(project.speakers) == 4
    assert all(person.voice_status == "ready" for person in project.speakers)
    assert [track.track_id for track in project.audio_tracks] == [
        "original",
        "focus-person-0001",
        "focus-person-0002",
        "focus-person-0003",
        "focus-person-0004",
    ]
    assert all(track.path.is_file() for track in project.audio_tracks)
    assert project.processing is not None
    assert project.processing.journal_path is not None
    assert project.processing.journal_path.is_file()
    assert progress[-1] == (1.0, "Ready to play")
    assert [value for value, _ in progress] == sorted(value for value, _ in progress)
    messages = [message for _, message in progress]
    assert "Tracked fixture faces" in messages
    assert any(message.startswith("Isolating person-0001:") for message in messages)


def test_prepare_video_keeps_unavailable_person_but_publishes_no_focus_track(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components(unavailable_person="person-0002")

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    unavailable = next(person for person in project.speakers if person.speaker_id == "person-0002")
    assert unavailable.voice_status == "unavailable"
    assert unavailable.enrollment_audio_path is None
    assert "focus-person-0002" not in {track.track_id for track in project.audio_tracks}


def test_prepare_video_pre_cancel_preserves_resumable_work_without_manifest(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    token.cancel()
    output_root = tmp_path / "projects"

    with pytest.raises(PipelineCancelled):
        prepare_video(
            sample_video,
            output_root,
            components=_components(),
            cancellation=token,
        )

    work_folders = list(output_root.glob(".*.work"))
    assert len(work_folders) == 1
    assert not (work_folders[0] / "manifest.json").exists()


def test_prepare_video_failure_preserves_work_for_retry(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components()

    def failing_tracker(*args, **kwargs):
        raise RuntimeError("tracking failed")

    components = PipelineComponents(
        tracker=failing_tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=components.enrollment_builder,
        target_engine=components.target_engine,
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )
    output_root = tmp_path / "projects"
    with pytest.raises(RuntimeError, match="tracking failed"):
        prepare_video(sample_video, output_root, components=components)

    work_folders = list(output_root.glob(".*.work"))
    assert len(work_folders) == 1
    prepared_source = work_folders[0] / "source.mp4"
    assert prepared_source.is_file()
    assert prepared_source.read_bytes() == sample_video.read_bytes()
    assert not (work_folders[0] / "manifest.json").exists()


def test_prepare_video_does_not_reuse_project_after_model_hash_change(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    original_components = _components()
    changed_components = PipelineComponents(
        tracker=original_components.tracker,
        merger=original_components.merger,
        active_scorer=original_components.active_scorer,
        enrollment_builder=original_components.enrollment_builder,
        target_engine=original_components.target_engine,
        activity_detector=original_components.activity_detector,
        model_hashes=(("fake", "cd" * 32),),
    )

    original = prepare_video(sample_video, output_root, components=original_components)
    changed = prepare_video(sample_video, output_root, components=changed_components)

    assert changed.root != original.root
    assert changed.processing is not None
    assert changed.processing.model_hashes == changed_components.model_hashes


def test_prepare_video_key_changes_with_component_implementation(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    original_components = _components()
    changed_components = PipelineComponents(
        tracker=original_components.tracker,
        merger=original_components.merger,
        active_scorer=original_components.active_scorer,
        enrollment_builder=original_components.enrollment_builder,
        target_engine=_WrongIdentityEngine(),
        activity_detector=original_components.activity_detector,
        model_hashes=original_components.model_hashes,
    )

    original = prepare_video(sample_video, output_root, components=original_components)
    changed = prepare_video(sample_video, output_root, components=changed_components)

    assert changed.root != original.root


def test_prepare_video_quarantines_and_rebuilds_corrupt_completed_audio(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    first = prepare_video(sample_video, output_root, components=_components())
    focus = next(track.path for track in first.audio_tracks if track.track_id != "original")
    focus.write_bytes(b"")

    rebuilt = prepare_video(sample_video, output_root, components=_components())

    assert focus.stat().st_size > 0
    assert rebuilt.root == first.root
    assert len(list(output_root.glob(f".{first.root.name}.invalid-*"))) == 1


def test_prepare_video_quarantines_nonfinite_completed_audio(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    first = prepare_video(sample_video, output_root, components=_components())
    focus = next(track.path for track in first.audio_tracks if track.track_id != "original")
    info = sf.info(focus)
    sf.write(
        focus,
        np.full((info.frames, info.channels), np.nan, dtype=np.float32),
        info.samplerate,
        subtype="FLOAT",
    )

    rebuilt = prepare_video(sample_video, output_root, components=_components())

    restored, _ = sf.read(next(t.path for t in rebuilt.audio_tracks if t.track_id != "original"))
    assert np.all(np.isfinite(restored))
    assert len(list(output_root.glob(f".{first.root.name}.invalid-*"))) == 1


def test_prepare_video_quarantines_finite_tampered_completed_audio(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    first = prepare_video(sample_video, output_root, components=_components())
    focus = next(track.path for track in first.audio_tracks if track.track_id != "original")
    info = sf.info(focus)
    sf.write(
        focus,
        np.zeros((info.frames, info.channels), dtype=np.float32),
        info.samplerate,
        subtype="FLOAT",
    )

    rebuilt = prepare_video(sample_video, output_root, components=_components())

    restored, _ = sf.read(next(t.path for t in rebuilt.audio_tracks if t.track_id != "original"))
    assert np.max(np.abs(restored)) > 0
    assert len(list(output_root.glob(f".{first.root.name}.invalid-*"))) == 1


def test_prepare_video_rejects_manifest_path_substitution(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    first = prepare_video(sample_video, output_root, components=_components())
    manifest_path = first.root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    original_path = next(
        item["path"] for item in manifest["audio_tracks"] if item["track_id"] == "original"
    )
    focus = next(
        item for item in manifest["audio_tracks"] if item["track_id"] != "original"
    )
    focus["path"] = original_path
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rebuilt = prepare_video(sample_video, output_root, components=_components())

    rebuilt_focus = next(
        track.path for track in rebuilt.audio_tracks if track.track_id == focus["track_id"]
    )
    assert rebuilt_focus != next(
        track.path for track in rebuilt.audio_tracks if track.track_id == "original"
    )
    assert len(list(output_root.glob(f".{first.root.name}.invalid-*"))) == 1


def test_tracklet_hash_includes_mouth_video_and_thumbnail_bytes(tmp_path: Path) -> None:
    mouth = tmp_path / "mouth.mp4"
    thumbnail = tmp_path / "thumbnail.jpg"
    mouth.write_bytes(b"mouth-v1")
    thumbnail.write_bytes(b"thumbnail-v1")
    tracklet = FaceTracklet(
        "tracklet-1",
        0,
        (FaceObservation(0.0, FaceBox(0.1, 0.1, 0.2, 0.2)),),
        mouth,
        representative_embedding=(1.0, 0.0),
        thumbnail_path=thumbnail,
    )
    original = _tracklet_hash(tracklet)

    mouth.write_bytes(b"mouth-v2")
    mouth_changed = _tracklet_hash(tracklet)
    thumbnail.write_bytes(b"thumbnail-v2")

    assert mouth_changed != original
    assert _tracklet_hash(tracklet) != mouth_changed


def test_prepare_video_refuses_symlinked_work_folder(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    token = CancellationToken()
    token.cancel()
    with pytest.raises(PipelineCancelled):
        prepare_video(sample_video, output_root, components=_components(), cancellation=token)
    work = next(output_root.glob(".*.work"))
    work.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    work.symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="symlink"):
        prepare_video(sample_video, output_root, components=_components())

    assert list(outside.iterdir()) == []


def test_prepare_video_recovers_from_corrupt_processing_journal(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    components = _components()
    tracker = _FailOnceTracker()
    components = PipelineComponents(
        tracker=tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=components.enrollment_builder,
        target_engine=components.target_engine,
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )
    with pytest.raises(RuntimeError, match="stop after normalization"):
        prepare_video(sample_video, output_root, components=components)
    work = next(output_root.glob(".*.work"))
    (work / "processing-journal.json").write_text("{", encoding="utf-8")

    recovered = prepare_video(sample_video, output_root, components=components)

    assert recovered.root.is_dir()
    assert list(recovered.root.glob("processing-journal.json.corrupt-*"))
    assert tracker.calls == 2


def test_prepare_video_reports_busy_output_folder(sample_video: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "projects"
    output_root.mkdir()

    with _processing_lock(output_root):
        with pytest.raises(PipelineBusyError, match="already"):
            prepare_video(sample_video, output_root, components=_components())


def test_prepare_video_cache_key_includes_component_runtime_configuration(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "projects"
    first_components = _components(unavailable_person=None)
    second_components = _components(unavailable_person="person-0002")

    first = prepare_video(sample_video, output_root, components=first_components)
    second = prepare_video(sample_video, output_root, components=second_components)

    assert first.root != second.root
    assert next(p for p in second.speakers if p.speaker_id == "person-0002").voice_status == "unavailable"


def test_prepare_video_stops_before_focus_render_when_activity_cancels(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    components = _components()

    def cancel_during_activity(path, mixture_path):
        token.cancel()
        return (TimeRange(0.2, 0.8),)

    components = PipelineComponents(
        tracker=components.tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=components.enrollment_builder,
        target_engine=components.target_engine,
        activity_detector=cancel_during_activity,
        model_hashes=components.model_hashes,
    )

    with pytest.raises(PipelineCancelled):
        prepare_video(
            sample_video,
            tmp_path / "projects",
            components=components,
            cancellation=token,
        )

    assert not list((tmp_path / "projects").glob(".*.work/audio/focus/*.wav"))


def test_prepare_video_activity_detector_receives_processing_mixture(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    seen = []
    base = _components()

    def record_inputs(target_path, mixture_path):
        seen.append((target_path.name, mixture_path.name))
        return (TimeRange(0.2, 0.8),)

    components = PipelineComponents(
        tracker=base.tracker,
        merger=base.merger,
        active_scorer=base.active_scorer,
        enrollment_builder=base.enrollment_builder,
        target_engine=base.target_engine,
        activity_detector=record_inputs,
        model_hashes=base.model_hashes,
    )

    prepare_video(sample_video, tmp_path / "projects", components=components)

    assert len(seen) == 4
    assert all(target.startswith("person-") for target, _ in seen)
    assert {mixture for _, mixture in seen} == {"processing-16k.wav"}


def test_prepare_video_rejects_ambiguous_duplicate_voice_enrollments(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components()
    components = PipelineComponents(
        tracker=components.tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=_DuplicateEnrollmentBuilder(None),
        target_engine=components.target_engine,
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert all(person.voice_status == "unavailable" for person in project.speakers)
    assert [track.track_id for track in project.audio_tracks] == ["original"]


def test_prepare_video_finalizes_every_enrollment_against_all_other_people(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components()
    builder = _TwoPhaseEnrollmentBuilder()
    components = PipelineComponents(
        tracker=components.tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=builder,
        target_engine=components.target_engine,
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert all(person.voice_status == "ready" for person in project.speakers)
    assert builder.other_counts == {
        "person-0001": [0, 3],
        "person-0002": [0, 3],
        "person-0003": [0, 3],
        "person-0004": [0, 3],
    }


def test_select_enrollment_tracklets_is_bounded_and_time_diverse(tmp_path: Path) -> None:
    tracklets = _single_person_tracklets(tmp_path, count=9, seconds=10.0)
    person = _speaker_for(tracklets)

    selected = _select_enrollment_tracklets(person, tracklets, target_seconds=30.0)

    assert len(selected) == 3
    assert selected[0].observations[0].time_seconds < 30.0
    assert 30.0 <= selected[1].observations[0].time_seconds < 60.0
    assert selected[2].observations[0].time_seconds >= 60.0


def test_enrollment_evidence_includes_only_overlapping_competitors(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", 10.0, 20.0, (1.0, 0.0))
    before = _tracklet(tmp_path, "before", 0.0, 5.0, (0.0, 1.0))
    competitor = _tracklet(tmp_path, "competitor", 15.0, 16.0, (0.0, 1.0))
    after = _tracklet(tmp_path, "after", 25.0, 30.0, (0.0, 1.0))

    evidence = _enrollment_evidence_tracklets(
        (target,),
        (before, target, competitor, after),
    )

    assert [item.tracklet_id for item in evidence] == ["target", "competitor"]


def test_enrollment_hash_covers_competing_speaker_scores(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", 10.0, 20.0, (1.0, 0.0))
    competitor = _tracklet(tmp_path, "competitor", 15.0, 16.0, (0.0, 1.0))
    person = _speaker_for((target,))
    first = _enrollment_evidence_hash(
        person,
        (target, competitor),
        {"target": "a", "competitor": "b"},
    )
    second = _enrollment_evidence_hash(
        person,
        (target, competitor),
        {"target": "a", "competitor": "changed"},
    )

    assert first != second


def test_prepare_video_fast_enrollment_avoids_scoring_unused_tracklets(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    scorer = _ActiveScorer()
    builder = _TwoPhaseEnrollmentBuilder()
    components = _single_person_components(tmp_path, scorer, builder)

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert [person.voice_status for person in project.speakers] == ["ready"]
    assert scorer.calls == 3


def test_prepare_video_expands_to_full_evidence_when_fast_enrollment_is_uncertain(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    scorer = _ActiveScorer()
    builder = _FullEvidenceEnrollmentBuilder(expected_tracklets=9)
    components = _single_person_components(tmp_path, scorer, builder)

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert [person.voice_status for person in project.speakers] == ["ready"]
    assert builder.collected_tracklet_counts == [3, 9]
    assert scorer.calls == 9


def test_prepare_video_expands_when_fast_enrollment_fails_voice_consistency(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    scorer = _ActiveScorer()
    builder = _FullEvidenceFinalizeBuilder(expected_tracklets=9)
    components = _single_person_components(tmp_path, scorer, builder)

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert [person.voice_status for person in project.speakers] == ["ready"]
    assert builder.collected_tracklet_counts == [3, 9]
    assert scorer.calls == 9


def test_prepare_video_does_not_publish_silent_target_stem(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components()
    components = PipelineComponents(
        tracker=components.tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=components.enrollment_builder,
        target_engine=_SilentEngine(),
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert all(person.voice_status == "unavailable" for person in project.speakers)
    assert [track.track_id for track in project.audio_tracks] == ["original"]


def test_prepare_video_rejects_wrong_speaker_target_stems(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    components = _components()
    components = PipelineComponents(
        tracker=components.tracker,
        merger=components.merger,
        active_scorer=components.active_scorer,
        enrollment_builder=components.enrollment_builder,
        target_engine=_WrongIdentityEngine(),
        activity_detector=components.activity_detector,
        model_hashes=components.model_hashes,
    )

    project = prepare_video(sample_video, tmp_path / "projects", components=components)

    assert [person.voice_status for person in project.speakers] == [
        "unavailable",
        "unavailable",
        "unavailable",
        "ready",
    ]
    assert [track.track_id for track in project.audio_tracks] == [
        "original",
        "focus-person-0004",
    ]


def test_target_validation_checks_late_timeline_identity(tmp_path: Path) -> None:
    target = tmp_path / "target.wav"
    audio = np.concatenate(
        (
            np.full(10 * 16_000, 0.1, dtype=np.float32),
            np.full(10 * 16_000, 0.4, dtype=np.float32),
        )
    )
    sf.write(target, audio, 16_000, subtype="FLOAT")

    with pytest.raises(TargetValidationError, match="identity"):
        _validate_target_identity(
            target,
            (TimeRange(0.0, 20.0),),
            (1.0, 0.0, 0.0, 0.0),
            _IdentityEngine(),
            (),
        )


def test_target_validation_rejects_two_late_windows_matching_another_person(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.wav"
    audio = np.concatenate(
        (
            np.full(8 * 16_000, 0.1, dtype=np.float32),
            np.full(2 * 16_000, 0.4, dtype=np.float32),
        )
    )
    sf.write(target, audio, 16_000, subtype="FLOAT")

    with pytest.raises(TargetValidationError, match="another"):
        _validate_target_identity(
            target,
            (TimeRange(0.0, 10.0),),
            (1.0, 0.0, 0.0, 0.0),
            _IdentityEngine(),
            ((0.0, 0.0, 0.0, 1.0),),
        )


def test_embedding_cosine_rejects_nonfinite_values() -> None:
    with pytest.raises(TargetValidationError, match="invalid"):
        _embedding_cosine((np.nan, 0.0), (1.0, 0.0))


def test_prepare_video_resume_reuses_tracking_scores_and_enrollments(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    token = CancellationToken()
    tracker = _FakeTracker()
    scorer = _ActiveScorer()
    enrollment_builder = _EnrollmentBuilder(None)
    engine = _CancelOnceEngine(token)
    components = PipelineComponents(
        tracker=tracker,
        merger=merge_tracklets,
        active_scorer=scorer,
        enrollment_builder=enrollment_builder,
        target_engine=engine,
        activity_detector=lambda path, mixture_path: (TimeRange(0.2, 0.8),),
        model_hashes=(("fake", "ab" * 32),),
    )
    output_root = tmp_path / "projects"

    with pytest.raises(PipelineCancelled):
        prepare_video(
            sample_video,
            output_root,
            components=components,
            cancellation=token,
        )
    counts_after_cancel = (tracker.calls, scorer.calls, enrollment_builder.calls)

    project = prepare_video(sample_video, output_root, components=components)

    assert counts_after_cancel == (1, 4, 4)
    assert (tracker.calls, scorer.calls, enrollment_builder.calls) == counts_after_cancel
    assert len(project.audio_tracks) == 5


def _tracklet(
    root: Path,
    tracklet_id: str,
    start_seconds: float,
    end_seconds: float,
    embedding: tuple[float, ...],
    *,
    quality: float = 0.5,
) -> FaceTracklet:
    mouth = root / f"{tracklet_id}.mp4"
    thumbnail = root / f"{tracklet_id}.jpg"
    mouth.touch()
    thumbnail.touch()
    frame_count = max(round((end_seconds - start_seconds) * 25), 1)
    observations = tuple(
        FaceObservation(
            start_seconds + frame / 25,
            FaceBox(0.2, 0.2, 0.2, 0.3),
        )
        for frame in range(frame_count)
    )
    return FaceTracklet(
        tracklet_id,
        0,
        observations,
        mouth,
        representative_embedding=embedding,
        thumbnail_path=thumbnail,
        quality_score=quality,
    )


def _single_person_tracklets(
    root: Path,
    *,
    count: int,
    seconds: float,
) -> tuple[FaceTracklet, ...]:
    return tuple(
        _tracklet(
            root,
            f"tracklet-{index + 1}",
            index * seconds,
            (index + 1) * seconds,
            (1.0, 0.0, 0.0, 0.0),
            quality=0.5 + index / 100,
        )
        for index in range(count)
    )


def _speaker_for(tracklets: tuple[FaceTracklet, ...]) -> SpeakerTrack:
    return SpeakerTrack(
        "person-0001",
        tuple(
            observation
            for tracklet in tracklets
            for observation in tracklet.observations
        ),
        tracklets[0].mouth_video_path,
        tracklet_ids=tuple(tracklet.tracklet_id for tracklet in tracklets),
        voice_status="unavailable",
    )


def _single_person_components(tmp_path, scorer, builder) -> PipelineComponents:
    tracker = _MultiTrackletTracker()
    return PipelineComponents(
        tracker=tracker,
        merger=merge_tracklets,
        active_scorer=scorer,
        enrollment_builder=builder,
        target_engine=_IdentityEngine(),
        activity_detector=lambda path, mixture_path: (TimeRange(0.2, 0.8),),
        model_hashes=(("fake", "ab" * 32),),
    )


def _components(unavailable_person: str | None = None) -> PipelineComponents:
    return PipelineComponents(
        tracker=_FakeTracker(),
        merger=merge_tracklets,
        active_scorer=_ActiveScorer(),
        enrollment_builder=_EnrollmentBuilder(unavailable_person),
        target_engine=_IdentityEngine(),
        activity_detector=lambda path, mixture_path: (TimeRange(0.2, 0.8),),
        model_hashes=(("fake", "ab" * 32),),
    )


class _FakeTracker:
    def __init__(self):
        self.calls = 0

    def __call__(self, video_path, output_dir, progress=None):
        self.calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        tracklets = []
        for index in range(4):
            mouth = output_dir / f"tracklet-{index + 1}.mp4"
            thumbnail = output_dir / f"tracklet-{index + 1}.jpg"
            mouth.touch()
            thumbnail.touch()
            observations = tuple(
                FaceObservation(frame / 25, FaceBox(0.1 + index * 0.2, 0.2, 0.1, 0.2))
                for frame in range(25)
            )
            embedding = tuple(1.0 if value == index else 0.0 for value in range(4))
            tracklets.append(
                FaceTracklet(
                    f"tracklet-{index + 1}",
                    0,
                    observations,
                    mouth,
                    representative_embedding=embedding,
                    thumbnail_path=thumbnail,
                    quality_score=0.5,
                )
            )
        if progress:
            progress(1.0, "Tracked fixture faces")
        return tuple(tracklets)


class _MultiTrackletTracker:
    def __call__(self, video_path, output_dir, progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        tracklets = _single_person_tracklets(output_dir, count=9, seconds=10.0)
        if progress:
            progress(1.0, "Tracked fixture faces")
        return tracklets


class _FailOnceTracker(_FakeTracker):
    def __call__(self, video_path, output_dir, progress=None):
        if self.calls == 0:
            self.calls += 1
            raise RuntimeError("stop after normalization")
        return super().__call__(video_path, output_dir, progress)


class _ActiveScorer:
    def __init__(self):
        self.calls = 0

    def score(self, processing_wav, tracklet, cancellation=None):
        self.calls += 1
        return (1.0,) * 25


class _EnrollmentBuilder:
    def __init__(self, unavailable_person):
        self.unavailable_person = unavailable_person
        self.calls = 0

    def build(
        self,
        person,
        tracklets,
        scores,
        processing_wav,
        output_wav,
        **kwargs,
    ):
        self.calls += 1
        if person.speaker_id == self.unavailable_person:
            raise EnrollmentUnavailableError("fixture has insufficient evidence")
        person_index = int(person.speaker_id.rsplit("-", 1)[1])
        audio = np.ones(16_000, dtype=np.float32) * (person_index / 10)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_wav, audio, 16_000, subtype="FLOAT")
        metadata = output_wav.with_suffix(".json")
        metadata.write_text("{}", encoding="utf-8")
        return VoiceEnrollment(
            person.speaker_id,
            output_wav,
            metadata,
            tuple(1.0 if index == person_index - 1 else 0.0 for index in range(4)),
            (TimeRange(0.0, 1.0),),
            1.0,
            (),
        )


class _IdentityEngine:
    def extract_chunk(self, mixture, enrollment):
        return np.full_like(mixture, float(np.mean(enrollment)), dtype=np.float32)

    def speaker_embedding(self, audio):
        person_index = min(max(round(float(np.mean(np.abs(audio))) * 10), 1), 4)
        return np.asarray(
            [1.0 if index == person_index - 1 else 0.0 for index in range(4)],
            dtype=np.float32,
        )


class _DuplicateEnrollmentBuilder(_EnrollmentBuilder):
    def build(self, person, tracklets, scores, processing_wav, output_wav, **kwargs):
        enrollment = super().build(
            person,
            tracklets,
            scores,
            processing_wav,
            output_wav,
            **kwargs,
        )
        audio = np.ones(16_000, dtype=np.float32) * 0.1
        sf.write(output_wav, audio, 16_000, subtype="FLOAT")
        return VoiceEnrollment(
            person.speaker_id,
            output_wav,
            enrollment.metadata_path,
            (1.0, 0.0, 0.0, 0.0),
            enrollment.source_ranges,
            enrollment.duration_seconds,
            enrollment.diagnostics,
        )


class _TwoPhaseEnrollmentBuilder:
    def __init__(self):
        self.other_counts = {}

    def collect(self, person, tracklets, scores, processing_wav):
        return person.speaker_id

    def finalize(self, person_id, output_wav, *, other_person_embeddings=()):
        self.other_counts.setdefault(person_id, []).append(len(other_person_embeddings))
        person_index = int(person_id.rsplit("-", 1)[1])
        audio = np.ones(16_000, dtype=np.float32) * (person_index / 10)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_wav, audio, 16_000, subtype="FLOAT")
        metadata = output_wav.with_suffix(".json")
        metadata.write_text("{}", encoding="utf-8")
        return VoiceEnrollment(
            person_id,
            output_wav,
            metadata,
            tuple(1.0 if index == person_index - 1 else 0.0 for index in range(4)),
            (TimeRange(0.0, 1.0),),
            1.0,
            (),
        )


class _FullEvidenceEnrollmentBuilder(_TwoPhaseEnrollmentBuilder):
    def __init__(self, expected_tracklets: int):
        super().__init__()
        self.expected_tracklets = expected_tracklets
        self.collected_tracklet_counts = []

    def collect(self, person, tracklets, scores, processing_wav):
        self.collected_tracklet_counts.append(len(person.tracklet_ids))
        if len(person.tracklet_ids) < self.expected_tracklets:
            raise EnrollmentUnavailableError("more evidence is required")
        return super().collect(person, tracklets, scores, processing_wav)


class _FullEvidenceFinalizeBuilder(_TwoPhaseEnrollmentBuilder):
    def __init__(self, expected_tracklets: int):
        super().__init__()
        self.expected_tracklets = expected_tracklets
        self.collected_tracklet_counts = []

    def collect(self, person, tracklets, scores, processing_wav):
        count = len(person.tracklet_ids)
        self.collected_tracklet_counts.append(count)
        return person.speaker_id, count

    def finalize(self, evidence, output_wav, *, other_person_embeddings=()):
        person_id, count = evidence
        if count < self.expected_tracklets:
            raise EnrollmentUnavailableError("voice candidates are inconsistent")
        return super().finalize(
            person_id,
            output_wav,
            other_person_embeddings=other_person_embeddings,
        )


class _SilentEngine(_IdentityEngine):
    def extract_chunk(self, mixture, enrollment):
        return np.zeros_like(mixture, dtype=np.float32)


class _WrongIdentityEngine(_IdentityEngine):
    def extract_chunk(self, mixture, enrollment):
        return np.full_like(mixture, 0.4, dtype=np.float32)


class _CancelOnceEngine(_IdentityEngine):
    def __init__(self, token):
        self.token = token
        self.calls = 0

    def extract_chunk(self, mixture, enrollment):
        self.calls += 1
        result = super().extract_chunk(mixture, enrollment)
        if self.calls == 1:
            self.token.cancel()
        return result
