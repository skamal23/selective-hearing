from __future__ import annotations

import fcntl
import hashlib
import inspect
import json
import os
import shutil
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence, Tuple

import numpy as np
import soundfile as sf

from . import recovery as recovery_policy
from .active_speaker import LRASDEngine
from .assets import MODEL_ASSETS, require_assets, sha256_file
from .association import (
    AssociationConfig,
    AssociationWindow,
    FaceVoiceAssociation,
    associate_faces_to_voices,
)
from .chunked_extraction import ExtractionCancelled, extract_long
from .diarization import (
    Diarization,
    FluidAudioDiarizer,
    parse_diarization,
)
from .domain import (
    AudioTrack,
    FaceBox,
    FaceObservation,
    FaceTracklet,
    PreparedProject,
    ProcessingMetadata,
    SpeakerTrack,
    TimeRange,
)
from .enrollment import (
    EnrollmentUnavailableError,
    VoiceEnrollment,
)
from .face_identity import (
    FaceDetector,
    FaceEmbedder,
    build_face_tracklets,
    merge_tracklets,
)
from .focus import render_focus
from .journal import JournalCorruptError, StageJournal
from .media import normalize_audio_timeline, probe_video
from .project import InvalidProjectError, load_project, save_manifest, validate_project_media
from .recovery import (
    candidate_quality,
    plausible_speaker_count,
    rank_association_people,
    retry_speaker_counts,
)
from .stems import StemError, build_enrollment, render_target_stems

ProgressCallback = Callable[[float, str], None]
_SOURCE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = (
    _SOURCE_ROOT
    if (_SOURCE_ROOT / "pyproject.toml").is_file()
    else Path.home() / "Library/Application Support/Selective Hearing"
)
PIPELINE_VERSION = "2"
DIARIZATION_PIPELINE_VERSION = "3"
_NOT_REUSABLE = object()


class PipelineCancelled(RuntimeError):
    pass


class PipelineBusyError(RuntimeError):
    pass


class TargetValidationError(RuntimeError):
    pass


class Tracker(Protocol):
    def __call__(self, video_path: Path, output_dir: Path, progress=None):
        ...


class ActivityDetector(Protocol):
    def __call__(
        self,
        target_path: Path,
        mixture_path: Path,
    ) -> Sequence[TimeRange]:
        ...


@dataclass(frozen=True)
class PipelineComponents:
    tracker: Tracker
    merger: Callable
    active_scorer: object
    enrollment_builder: object
    target_engine: object
    activity_detector: ActivityDetector
    model_hashes: Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class DiarizationPipelineComponents:
    tracker: Tracker
    merger: Callable
    diarizer: object
    active_scorer: object
    overlap_extractor: object | None
    model_hashes: Tuple[Tuple[str, str], ...]
    association_config: AssociationConfig = AssociationConfig()
    enrollment_minimum_seconds: float = 1.5


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


class _WorkProgress:
    _STAGES = {
        "source": (0.00, 0.02),
        "audio": (0.02, 0.06),
        "faces": (0.06, 0.38),
        "diarization": (0.38, 0.43),
        "association": (0.43, 0.64),
        "stems": (0.64, 0.97),
        "voices": (0.38, 0.64),
        "targets": (0.64, 0.97),
        "publish": (0.97, 1.00),
    }

    def __init__(self, callback: Optional[ProgressCallback]) -> None:
        self.callback = callback
        self.last_value = 0.0

    def update(self, stage: str, fraction: float, message: str) -> None:
        if stage not in self._STAGES:
            raise ValueError(f"unknown progress stage: {stage}")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("progress fraction must be between zero and one")
        if self.callback:
            start, end = self._STAGES[stage]
            value = max(self.last_value, start + (end - start) * fraction)
            self.last_value = value
            self.callback(value, message)

    def finish(self) -> None:
        if self.callback:
            self.last_value = 1.0
            self.callback(1.0, "Ready to play")


def default_components(project_root: Path = PROJECT_ROOT) -> DiarizationPipelineComponents:
    require_assets(project_root)
    detector = FaceDetector(project_root / MODEL_ASSETS["yunet"].relative_path)
    embedder = FaceEmbedder(project_root / MODEL_ASSETS["sface"].relative_path)
    active_scorer = LRASDEngine(project_root / MODEL_ASSETS["lr_asd"].relative_path)

    def tracker(video_path: Path, output_dir: Path, progress=None):
        return build_face_tracklets(video_path, output_dir, detector, embedder, progress)

    helper = project_root / "native/diarizer/.build/release/selective-hearing-diarizer"
    if not helper.is_file():
        raise FileNotFoundError(
            "FluidAudio helper is missing. Run scripts/bootstrap.sh before starting the app."
        )
    model_hashes = tuple((name, asset.sha256) for name, asset in MODEL_ASSETS.items()) + (
        ("fluid_audio_helper", sha256_file(helper)),
    )
    return DiarizationPipelineComponents(
        tracker=tracker,
        merger=merge_tracklets,
        diarizer=FluidAudioDiarizer(helper),
        active_scorer=active_scorer,
        overlap_extractor=None,
        model_hashes=model_hashes,
    )


def prepare_video(
    input_path: Path,
    output_root: Path,
    *,
    progress: Optional[ProgressCallback] = None,
    cancellation: Optional[CancellationToken] = None,
    components: Optional[PipelineComponents | DiarizationPipelineComponents] = None,
) -> PreparedProject:
    root = output_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _processing_lock(root):
        selected = components or default_components()
        if isinstance(selected, DiarizationPipelineComponents):
            return _prepare_video_diarization(
                input_path,
                root,
                progress=progress,
                cancellation=cancellation,
                components=selected,
            )
        return _prepare_video(
            input_path,
            root,
            progress=progress,
            cancellation=cancellation,
            components=selected,
        )


def _prepare_video_diarization(
    input_path: Path,
    output_root: Path,
    *,
    progress: Optional[ProgressCallback],
    cancellation: Optional[CancellationToken],
    components: DiarizationPipelineComponents,
) -> PreparedProject:
    input_path = input_path.expanduser().resolve()
    info = probe_video(input_path)
    source_hash = sha256_file(input_path)
    configuration_hash = hashlib.sha256(
        json.dumps(
            {
                "implementation": _pipeline_implementation_hash_v3(components),
                "models": dict(components.model_hashes),
                "pipeline": DIARIZATION_PIPELINE_VERSION,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    project_key = (
        f"{input_path.stem}-{source_hash[:12]}-v{DIARIZATION_PIPELINE_VERSION}-"
        f"{configuration_hash[:8]}"
    )
    final_root = output_root / f"{project_key}-prepared"
    _validate_workspace_path(output_root, final_root)
    if (final_root / "manifest.json").is_file():
        try:
            completed = load_project(final_root / "manifest.json")
            validate_project_media(completed)
            return completed
        except InvalidProjectError:
            invalid = output_root / f".{final_root.name}.invalid-{uuid.uuid4().hex[:8]}"
            final_root.rename(invalid)

    work_root = output_root / f".{project_key}.work"
    _validate_workspace_path(output_root, work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    token = cancellation or CancellationToken()
    reporter = _WorkProgress(progress)
    journal_path = work_root / "processing-journal.json"
    try:
        journal = StageJournal(journal_path)
    except JournalCorruptError:
        journal_path.replace(journal_path.with_name(f"{journal_path.name}.corrupt-{uuid.uuid4().hex[:8]}"))
        journal = StageJournal(journal_path)
    _check_cancelled(token)

    source = work_root / f"source{input_path.suffix.lower()}"
    if not source.is_file() or sha256_file(source) != source_hash:
        shutil.copy2(input_path, source)
    reporter.update("source", 1.0, "Source video is ready")

    audio_dir = work_root / "audio"
    playback_wav = audio_dir / "original-playback.wav"
    processing_wav = audio_dir / "processing-16k.wav"
    normalize_inputs = {"source": source_hash, "pipeline": DIARIZATION_PIPELINE_VERSION}
    normalize_record = journal.get("normalize")
    if not (
        journal.is_reusable("normalize", inputs=normalize_inputs)
        and normalize_record is not None
        and playback_wav.is_file()
        and processing_wav.is_file()
        and dict(normalize_record.outputs).get("playback") == sha256_file(playback_wav)
        and dict(normalize_record.outputs).get("processing") == sha256_file(processing_wav)
    ):
        journal.begin("normalize", inputs=normalize_inputs)
        try:
            normalize_audio_timeline(source, playback_wav, processing_wav, info.duration_seconds)
            journal.complete(
                "normalize",
                outputs={"playback": sha256_file(playback_wav), "processing": sha256_file(processing_wav)},
            )
        except Exception as error:
            journal.fail("normalize", _error_message(error))
            raise
    reporter.update("audio", 1.0, "Audio timeline is aligned")
    _check_cancelled(token)

    faces_dir = work_root / "faces"
    tracklets_cache = faces_dir / "tracklets.json"
    tracking_inputs = {"source": source_hash, "models": _hash_mapping(components.model_hashes)}
    tracking_record = journal.get("tracklets")
    tracklets = None
    if (
        journal.is_reusable("tracklets", inputs=tracking_inputs)
        and tracking_record is not None
        and tracklets_cache.is_file()
        and dict(tracking_record.outputs).get("cache") == sha256_file(tracklets_cache)
    ):
        try:
            tracklets = _load_tracklets_cache(tracklets_cache, work_root)
            if dict(tracking_record.outputs).get("summary") != _tracklet_summary_hash(tracklets):
                tracklets = None
        except (OSError, ValueError, KeyError, TypeError):
            tracklets = None
    if tracklets is None:
        journal.begin("tracklets", inputs=tracking_inputs)
        try:
            def tracking_progress(value, message):
                _check_cancelled(token)
                reporter.update("faces", value, message)

            tracklets = tuple(components.tracker(source, faces_dir, tracking_progress))
            if not tracklets:
                raise RuntimeError("No stable faces were found in this video")
            _write_tracklets_cache(tracklets_cache, work_root, tracklets)
            journal.complete(
                "tracklets",
                outputs={"cache": sha256_file(tracklets_cache), "summary": _tracklet_summary_hash(tracklets)},
            )
        except Exception as error:
            journal.fail("tracklets", _error_message(error))
            raise
    people = tuple(components.merger(tracklets))
    if not people:
        raise RuntimeError("No persistent people were found in this video")
    reporter.update("faces", 1.0, f"Found {len(people)} persistent person(s)")
    _check_cancelled(token)

    association_people = rank_association_people(
        people,
        tracklets,
        minimum_evidence_seconds=components.association_config.minimum_evidence_seconds,
    )
    association_tracklet_ids = {
        tracklet_id
        for person in association_people
        for tracklet_id in person.tracklet_ids
    }
    association_tracklets = tuple(
        item for item in tracklets if item.tracklet_id in association_tracklet_ids
    )
    tracklet_by_id = {item.tracklet_id: item for item in association_tracklets}
    score_cache = {}
    score_calls = 0

    def score(window: AssociationWindow):
        nonlocal score_calls
        _check_cancelled(token)
        key = (
            window.tracklet_id,
            round(window.start_seconds, 4),
            round(window.end_seconds, 4),
        )
        cached = score_cache.get(key)
        if cached is not None:
            return cached
        score_calls += 1
        reporter.update(
            "association",
            min(0.9, score_calls / max(len(association_tracklets) * 6, 1)),
            "Matching visible speakers to voices",
        )
        result = tuple(
            components.active_scorer.score_window(
                processing_wav,
                tracklet_by_id[window.tracklet_id],
                window.start_seconds,
                window.end_seconds,
                cancellation=token,
            )
        )
        score_cache[key] = result
        return result

    def associations_for(
        candidate: Diarization,
        config: AssociationConfig,
    ):
        partial = associate_faces_to_voices(
            association_people,
            association_tracklets,
            candidate,
            score,
            config=config,
        )
        return _complete_associations(people, partial)

    recovery_config = replace(
        components.association_config,
        maximum_windows_per_pair=max(
            components.association_config.maximum_windows_per_pair,
            4,
        ),
    )
    diarization_path = audio_dir / "diarization.json"
    diarization_inputs = {
        "audio": sha256_file(processing_wav),
        "implementation": _implementation_source_hash(components.diarizer),
        "pipeline": _pipeline_implementation_hash_v3(components),
    }
    diarization_record = journal.get("diarization")
    diarization = None
    if (
        journal.is_reusable("diarization", inputs=diarization_inputs)
        and diarization_record is not None
        and diarization_path.is_file()
        and dict(diarization_record.outputs).get("json") == sha256_file(diarization_path)
    ):
        try:
            diarization = parse_diarization(
                json.loads(diarization_path.read_text(encoding="utf-8")),
                expected_duration_seconds=info.duration_seconds,
            )
        except (OSError, ValueError, json.JSONDecodeError):
            diarization = None
    if diarization is None:
        journal.begin("diarization", inputs=diarization_inputs)
        try:
            reporter.update("diarization", 0.1, "Identifying voices across the video")
            automatic = components.diarizer.diarize(
                processing_wav, info.duration_seconds, cancellation=token
            )
            associations = list(
                associations_for(automatic, components.association_config)
            )
            diarization = automatic
            best_quality = candidate_quality(diarization, associations)
            plausible_count = plausible_speaker_count(
                people,
                tracklets,
                minimum_evidence_seconds=(
                    components.association_config.minimum_evidence_seconds
                ),
            )
            automatic_count = len(automatic.speaker_ids)
            needs_recovery = (
                plausible_count > automatic_count
                or best_quality.ready_count < min(plausible_count, automatic_count)
            )
            counts = ()
            if needs_recovery:
                try:
                    expanded_associations = list(
                        associations_for(automatic, recovery_config)
                    )
                except Exception:
                    _check_cancelled(token)
                else:
                    associations = expanded_associations
                    best_quality = candidate_quality(diarization, associations)
                    counts = retry_speaker_counts(
                        automatic_count,
                        plausible_people=plausible_count,
                    )
            for index, speaker_count in enumerate(counts, start=1):
                _check_cancelled(token)
                reporter.update(
                    "diarization",
                    min(0.9, 0.1 + 0.8 * index / max(len(counts), 1)),
                    f"Checking a {speaker_count}-voice interpretation",
                )
                try:
                    candidate = components.diarizer.diarize(
                        processing_wav,
                        info.duration_seconds,
                        speaker_count=speaker_count,
                        cancellation=token,
                    )
                    candidate_associations = list(
                        associations_for(candidate, recovery_config)
                    )
                except Exception:
                    _check_cancelled(token)
                    continue
                quality = candidate_quality(candidate, candidate_associations)
                if quality > best_quality:
                    diarization = candidate
                    associations = candidate_associations
                    best_quality = quality
            _atomic_json(diarization_path, _diarization_payload(diarization))
            journal.complete("diarization", outputs={"json": sha256_file(diarization_path)})
        except Exception as error:
            journal.fail("diarization", _error_message(error))
            raise
    else:
        try:
            associations = list(associations_for(diarization, recovery_config))
        except Exception:
            _check_cancelled(token)
            associations = list(
                associations_for(diarization, components.association_config)
            )
    reporter.update("diarization", 1.0, f"Found {len(diarization.speaker_ids)} distinct voice(s)")
    _check_cancelled(token)

    reporter.update(
        "association",
        1.0,
        f"Matched {sum(item.status == 'ready' for item in associations)} reliable voice(s)",
    )
    _check_cancelled(token)

    enrollments = {}
    for index, association in enumerate(tuple(associations)):
        if association.status != "ready" or association.audio_speaker_id is None:
            continue
        path = audio_dir / "enrollment" / f"{association.audio_speaker_id}.wav"
        try:
            build_enrollment(
                processing_wav,
                diarization,
                association.audio_speaker_id,
                path,
                minimum_seconds=components.enrollment_minimum_seconds,
            )
        except StemError:
            associations[index] = replace(
                association,
                audio_speaker_id=None,
                status="unavailable",
                reason="insufficient-clean-enrollment",
            )
        else:
            enrollments[association.audio_speaker_id] = path

    reporter.update("stems", 0.1, "Building instant voice tracks")
    stem_paths = render_target_stems(
        playback_wav,
        processing_wav,
        diarization,
        associations,
        enrollments,
        audio_dir / "focus",
        extractor=components.overlap_extractor,
    )
    reporter.update("stems", 1.0, "Built target-only voice tracks")
    _check_cancelled(token)

    association_by_person = {item.person_id: item for item in associations}
    published_people = []
    audio_tracks = [AudioTrack("original", "Original", playback_wav)]
    for person_index, person in enumerate(people, start=1):
        association = association_by_person[person.speaker_id]
        ready = association.status == "ready" and person.speaker_id in stem_paths
        activity = (
            _speaker_activity(diarization, association.audio_speaker_id)
            if ready and association.audio_speaker_id is not None
            else ()
        )
        enrollment_path = (
            enrollments.get(association.audio_speaker_id)
            if association.audio_speaker_id is not None
            else None
        )
        published_people.append(
            replace(
                person,
                activity=activity,
                enrollment_audio_path=enrollment_path,
                voice_status="ready" if ready else "unavailable",
                audio_speaker_id=association.audio_speaker_id if ready else None,
                association_evidence_seconds=association.evidence_seconds,
                association_purity=association.purity,
                association_margin=association.margin,
                association_reason=association.reason,
            )
        )
        if ready:
            audio_tracks.append(
                AudioTrack(
                    f"focus-{person.speaker_id}",
                    f"Person {person_index}",
                    stem_paths[person.speaker_id],
                    person.speaker_id,
                )
            )

    reporter.update("publish", 0.25, "Saving prepared video")
    processing = ProcessingMetadata(
        pipeline_version=DIARIZATION_PIPELINE_VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        model_hashes=components.model_hashes,
        artifact_hashes=_published_artifact_hashes(
            work_root,
            source,
            tracklets,
            published_people,
            audio_tracks,
            extra_paths=(diarization_path,),
        ),
        journal_path=journal_path,
    )
    project = PreparedProject(
        root=work_root,
        source_video=source,
        duration_seconds=info.duration_seconds,
        speakers=tuple(published_people),
        audio_tracks=tuple(audio_tracks),
        tracklets=tracklets,
        processing=processing,
        diarization_path=diarization_path,
        version=3,
    )
    save_manifest(project)
    if final_root.exists():
        raise RuntimeError(f"Completed project already exists: {final_root}")
    work_root.rename(final_root)
    reporter.finish()
    completed = load_project(final_root / "manifest.json")
    validate_project_media(completed)
    return completed


def _prepare_video(
    input_path: Path,
    output_root: Path,
    *,
    progress: Optional[ProgressCallback] = None,
    cancellation: Optional[CancellationToken] = None,
    components: Optional[PipelineComponents] = None,
) -> PreparedProject:
    input_path = input_path.expanduser().resolve()
    info = probe_video(input_path)
    source_hash = sha256_file(input_path)
    expected_model_hashes = (
        components.model_hashes
        if components is not None
        else tuple((name, asset.sha256) for name, asset in MODEL_ASSETS.items())
    )
    configuration_hash = hashlib.sha256(
        json.dumps(
            {
                "implementation": _pipeline_implementation_hash(components),
                "models": dict(expected_model_hashes),
                "pipeline": PIPELINE_VERSION,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    project_key = (
        f"{input_path.stem}-{source_hash[:12]}-v{PIPELINE_VERSION}-{configuration_hash[:8]}"
    )
    final_root = output_root / f"{project_key}-prepared"
    _validate_workspace_path(output_root, final_root)
    if (final_root / "manifest.json").is_file():
        try:
            completed = load_project(final_root / "manifest.json")
            validate_project_media(completed)
            return completed
        except InvalidProjectError:
            invalid_root = output_root / f".{final_root.name}.invalid-{uuid.uuid4().hex[:8]}"
            final_root.rename(invalid_root)
    work_root = output_root / f".{project_key}.work"
    _validate_workspace_path(output_root, work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    token = cancellation or CancellationToken()
    _check_cancelled(token)
    component_set = components or default_components()
    reporter = _WorkProgress(progress)
    journal_path = work_root / "processing-journal.json"
    try:
        journal = StageJournal(journal_path)
    except JournalCorruptError:
        quarantine = journal_path.with_name(
            f"{journal_path.name}.corrupt-{uuid.uuid4().hex[:8]}"
        )
        journal_path.replace(quarantine)
        journal = StageJournal(journal_path)

    source = work_root / f"source{input_path.suffix.lower()}"
    if not source.is_file() or sha256_file(source) != source_hash:
        shutil.copy2(input_path, source)
    reporter.update("source", 1.0, "Source video is ready")
    _check_cancelled(token)

    audio_dir = work_root / "audio"
    playback_wav = audio_dir / "original-playback.wav"
    processing_wav = audio_dir / "processing-16k.wav"
    normalize_inputs = {"source": source_hash, "pipeline": PIPELINE_VERSION}
    normalize_record = journal.get("normalize")
    normalize_reusable = (
        journal.is_reusable("normalize", inputs=normalize_inputs)
        and playback_wav.is_file()
        and processing_wav.is_file()
        and normalize_record is not None
        and dict(normalize_record.outputs).get("playback") == sha256_file(playback_wav)
        and dict(normalize_record.outputs).get("processing") == sha256_file(processing_wav)
    )
    if not normalize_reusable:
        journal.begin("normalize", inputs=normalize_inputs)
        try:
            normalize_audio_timeline(
                source,
                playback_wav,
                processing_wav,
                info.duration_seconds,
            )
            journal.complete(
                "normalize",
                outputs={
                    "playback": sha256_file(playback_wav),
                    "processing": sha256_file(processing_wav),
                },
            )
        except Exception as error:
            journal.fail("normalize", _error_message(error))
            raise
    reporter.update("audio", 1.0, "Audio timeline is aligned")
    _check_cancelled(token)
    processing_hash = sha256_file(processing_wav)

    faces_dir = work_root / "faces"
    tracklets_cache = faces_dir / "tracklets.json"
    tracking_inputs = {
        "source": source_hash,
        "models": _hash_mapping(component_set.model_hashes),
    }
    tracking_record = journal.get("tracklets")
    tracklets = None
    if (
        journal.is_reusable("tracklets", inputs=tracking_inputs)
        and tracking_record is not None
        and tracklets_cache.is_file()
        and dict(tracking_record.outputs).get("cache") == sha256_file(tracklets_cache)
    ):
        try:
            tracklets = _load_tracklets_cache(tracklets_cache, work_root)
            if dict(tracking_record.outputs).get("summary") != _tracklet_summary_hash(tracklets):
                tracklets = None
        except (OSError, ValueError, KeyError, TypeError):
            tracklets = None
    if tracklets is None:
        journal.begin("tracklets", inputs=tracking_inputs)
        try:
            def tracking_progress(value, message):
                _check_cancelled(token)
                reporter.update("faces", value, message)

            tracklets = tuple(component_set.tracker(source, faces_dir, tracking_progress))
            if not tracklets:
                raise RuntimeError("No stable faces were found in this video")
            _write_tracklets_cache(tracklets_cache, work_root, tracklets)
            journal.complete(
                "tracklets",
                outputs={
                    "cache": sha256_file(tracklets_cache),
                    "summary": _tracklet_summary_hash(tracklets),
                },
            )
        except Exception as error:
            journal.fail("tracklets", _error_message(error))
            raise
    else:
        reporter.update("faces", 1.0, "Loaded persistent faces")
    people = tuple(component_set.merger(tracklets))
    if not people:
        raise RuntimeError("No persistent people were found in this video")
    reporter.update("faces", 1.0, f"Found {len(people)} persistent person(s)")
    _check_cancelled(token)

    scores_dir = work_root / "active-speaker"
    scores_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    score_hashes = {}
    scored_count = 0

    def ensure_scores(requested_tracklets) -> None:
        nonlocal scored_count
        for tracklet in requested_tracklets:
            if tracklet.tracklet_id in scores:
                continue
            _check_cancelled(token)
            key = f"active/{tracklet.tracklet_id}"
            inputs = {
                "audio": processing_hash,
                "tracklet": _tracklet_hash(tracklet),
                "model": _model_hash(component_set.model_hashes, "lr_asd"),
            }
            path = scores_dir / f"{tracklet.tracklet_id}.npy"
            record = journal.get(key)
            values = None
            if (
                journal.is_reusable(key, inputs=inputs)
                and record is not None
                and path.is_file()
                and dict(record.outputs).get("scores") == sha256_file(path)
            ):
                try:
                    cached = np.load(path, allow_pickle=False)
                    if cached.ndim == 1 and len(cached) and np.all(np.isfinite(cached)):
                        values = tuple(float(value) for value in cached)
                except (OSError, ValueError):
                    values = None
            if values is None:
                journal.begin(key, inputs=inputs)
                try:
                    values = tuple(
                        float(value)
                        for value in component_set.active_scorer.score(
                            processing_wav,
                            tracklet,
                            cancellation=token,
                        )
                    )
                    if not values or not np.all(np.isfinite(values)):
                        raise RuntimeError("Active-speaker model produced invalid scores")
                    np.save(path, np.asarray(values, dtype=np.float32))
                    journal.complete(key, outputs={"scores": sha256_file(path)})
                except Exception as error:
                    journal.fail(key, _error_message(error))
                    raise
            scores[tracklet.tracklet_id] = values
            score_hashes[tracklet.tracklet_id] = sha256_file(path)
            scored_count += 1
            reporter.update(
                "voices",
                0.70 * scored_count / len(tracklets),
                f"Checked visible speech for {tracklet.tracklet_id}",
            )

    audio_tracks = [AudioTrack("original", "Original", playback_wav)]
    enrollments = {}
    pending_evidence = {}
    provisional_enrollments = {}
    published_people = []
    enrollment_builder = component_set.enrollment_builder
    two_phase_enrollment = callable(getattr(enrollment_builder, "collect", None)) and callable(
        getattr(enrollment_builder, "finalize", None)
    )
    if not two_phase_enrollment:
        ensure_scores(tracklets)
    enrollment_done = 0
    for person in people:
        _check_cancelled(token)
        enrollment_path = audio_dir / "enrollment" / f"{person.speaker_id}.wav"
        enrollment_cache = enrollment_path.with_suffix(".cache.json")
        enrollment_key = f"enrollment/{person.speaker_id}"
        enrollment = _NOT_REUSABLE
        if two_phase_enrollment:
            full_targets = tuple(
                tracklet
                for tracklet in tracklets
                if tracklet.tracklet_id in person.tracklet_ids
            )
            fast_targets = _select_enrollment_tracklets(person, tracklets)
            attempts = [fast_targets]
            if {item.tracklet_id for item in fast_targets} != {
                item.tracklet_id for item in full_targets
            }:
                attempts.append(full_targets)
            for attempt_index, target_tracklets in enumerate(attempts):
                evidence_tracklets = _enrollment_evidence_tracklets(
                    target_tracklets,
                    tracklets,
                )
                ensure_scores(evidence_tracklets)
                evidence_person = replace(
                    person,
                    tracklet_ids=tuple(item.tracklet_id for item in target_tracklets),
                )
                enrollment_inputs = {
                    "audio": processing_hash,
                    "evidence": _enrollment_evidence_hash(
                        evidence_person,
                        evidence_tracklets,
                        score_hashes,
                    ),
                    "models": _hash_mapping(component_set.model_hashes),
                    "pipeline": PIPELINE_VERSION,
                }
                enrollment = _reusable_enrollment(
                    journal,
                    enrollment_key,
                    enrollment_inputs,
                    enrollment_path,
                    enrollment_cache,
                )
                if enrollment is not _NOT_REUSABLE:
                    break
                journal.begin(enrollment_key, inputs=enrollment_inputs)
                try:
                    evidence = enrollment_builder.collect(
                        evidence_person,
                        evidence_tracklets,
                        scores,
                        processing_wav,
                    )
                    provisional = enrollment_builder.finalize(
                        evidence,
                        enrollment_path,
                    )
                except EnrollmentUnavailableError as error:
                    enrollment_path.unlink(missing_ok=True)
                    enrollment_path.with_suffix(".json").unlink(missing_ok=True)
                    if attempt_index + 1 < len(attempts):
                        journal.cancel(
                            enrollment_key,
                            "Fast evidence was inconclusive; expanding to full evidence",
                        )
                        continue
                    _write_enrollment_cache(
                        enrollment_cache,
                        {"status": "unavailable", "message": _error_message(error)},
                    )
                    journal.complete(
                        enrollment_key,
                        outputs={"cache": sha256_file(enrollment_cache)},
                    )
                    enrollment = None
                except Exception as error:
                    journal.fail(enrollment_key, _error_message(error))
                    raise
                else:
                    pending_evidence[person.speaker_id] = (
                        evidence,
                        enrollment_path,
                        enrollment_cache,
                        enrollment_key,
                    )
                    provisional_enrollments[person.speaker_id] = provisional
                break
            if person.speaker_id in pending_evidence:
                continue
        else:
            enrollment_inputs = {
                "audio": processing_hash,
                "evidence": _enrollment_evidence_hash(person, tracklets, score_hashes),
                "models": _hash_mapping(component_set.model_hashes),
                "pipeline": PIPELINE_VERSION,
            }
            enrollment = _reusable_enrollment(
                journal,
                enrollment_key,
                enrollment_inputs,
                enrollment_path,
                enrollment_cache,
            )
            if enrollment is _NOT_REUSABLE:
                journal.begin(enrollment_key, inputs=enrollment_inputs)
                try:
                    enrollment = enrollment_builder.build(
                        person,
                        tracklets,
                        scores,
                        processing_wav,
                        enrollment_path,
                    )
                except EnrollmentUnavailableError as error:
                    _write_enrollment_cache(
                        enrollment_cache,
                        {"status": "unavailable", "message": _error_message(error)},
                    )
                    journal.complete(
                        enrollment_key,
                        outputs={"cache": sha256_file(enrollment_cache)},
                    )
                    enrollment = None
                else:
                    _write_enrollment_cache(
                        enrollment_cache,
                        _enrollment_payload(enrollment),
                    )
                    journal.complete(
                        enrollment_key,
                        outputs={
                            "cache": sha256_file(enrollment_cache),
                            "wav": sha256_file(enrollment.path),
                        },
                    )
        if enrollment is None:
            enrollments[person.speaker_id] = None
            enrollment_done += 1
            reporter.update(
                "voices",
                0.70 + 0.30 * enrollment_done / len(people),
                f"{person.speaker_id} has insufficient voice evidence",
            )
            continue
        enrollments[person.speaker_id] = enrollment
        enrollment_done += 1
        reporter.update(
            "voices",
            0.70 + 0.30 * enrollment_done / len(people),
            f"Learned the voice of {person.speaker_id}",
        )

    if pending_evidence:
        comparison_enrollments = {
            **{person_id: item for person_id, item in enrollments.items() if item is not None},
            **provisional_enrollments,
        }
        for person_id, (evidence, enrollment_path, enrollment_cache, enrollment_key) in (
            pending_evidence.items()
        ):
            try:
                enrollment = enrollment_builder.finalize(
                    evidence,
                    enrollment_path,
                    other_person_embeddings=tuple(
                        item.embedding
                        for other_id, item in comparison_enrollments.items()
                        if other_id != person_id
                    ),
                )
            except EnrollmentUnavailableError as error:
                enrollment_path.unlink(missing_ok=True)
                enrollment_path.with_suffix(".json").unlink(missing_ok=True)
                _write_enrollment_cache(
                    enrollment_cache,
                    {"status": "unavailable", "message": _error_message(error)},
                )
                journal.complete(
                    enrollment_key,
                    outputs={"cache": sha256_file(enrollment_cache)},
                )
                enrollments[person_id] = None
                enrollment_done += 1
                reporter.update(
                    "voices",
                    0.70 + 0.30 * enrollment_done / len(people),
                    f"{person_id} has insufficient voice evidence",
                )
            except Exception as error:
                journal.fail(enrollment_key, _error_message(error))
                raise
            else:
                _write_enrollment_cache(enrollment_cache, _enrollment_payload(enrollment))
                journal.complete(
                    enrollment_key,
                    outputs={
                        "cache": sha256_file(enrollment_cache),
                        "wav": sha256_file(enrollment.path),
                    },
                )
                enrollments[person_id] = enrollment
                enrollment_done += 1
                reporter.update(
                    "voices",
                    0.70 + 0.30 * enrollment_done / len(people),
                    f"Learned the voice of {person_id}",
                )

    ambiguous_people = set()
    available_enrollments = [item for item in enrollments.values() if item is not None]
    for index, first in enumerate(available_enrollments):
        for second in available_enrollments[index + 1 :]:
            if _embedding_cosine(first.embedding, second.embedding) >= 0.50:
                ambiguous_people.update((first.person_id, second.person_id))

    extractable_people = [
        person
        for person in people
        if enrollments[person.speaker_id] is not None
        and person.speaker_id not in ambiguous_people
    ]
    extraction_index = 0
    for person_index, person in enumerate(people, start=1):
        enrollment = enrollments[person.speaker_id]
        if enrollment is None:
            published_people.append(replace(person, voice_status="unavailable"))
            continue
        if person.speaker_id in ambiguous_people:
            published_people.append(replace(person, voice_status="unavailable"))
            reporter.update(
                "targets",
                extraction_index / max(len(extractable_people), 1),
                f"{person.speaker_id} has ambiguous voice evidence",
            )
            continue
        _check_cancelled(token)

        target_path = audio_dir / "target" / f"{person.speaker_id}.wav"
        reporter.update(
            "targets",
            extraction_index / max(len(extractable_people), 1),
            f"Isolating {person.speaker_id}",
        )
        try:
            extract_long(
                component_set.target_engine,
                processing_wav,
                _read_mono(enrollment.path),
                target_path,
                journal,
                stage_prefix=f"extract/{person.speaker_id}",
                model_hash=_model_hash(component_set.model_hashes, "target_extractor"),
                cancellation=token,
                progress=lambda value, message, person_id=person.speaker_id, base=extraction_index: reporter.update(
                    "targets",
                    (base + value) / max(len(extractable_people), 1),
                    f"Isolating {person_id}: {message}",
                ),
                source_hash=processing_hash,
            )
        except ExtractionCancelled as error:
            raise PipelineCancelled(str(error)) from error
        _check_cancelled(token)

        activity = tuple(component_set.activity_detector(target_path, processing_wav))
        _check_cancelled(token)
        try:
            _validate_target_identity(
                target_path,
                activity,
                enrollment.embedding,
                component_set.target_engine,
                tuple(
                    item.embedding
                    for item in available_enrollments
                    if item.person_id != person.speaker_id
                ),
            )
        except TargetValidationError:
            published_people.append(
                replace(
                    person,
                    enrollment_audio_path=enrollment.path,
                    voice_status="unavailable",
                )
            )
            extraction_index += 1
            reporter.update(
                "targets",
                extraction_index / max(len(extractable_people), 1),
                f"{person.speaker_id} target voice failed validation",
            )
            continue
        _check_cancelled(token)
        focus_path = audio_dir / "focus" / f"{person.speaker_id}.wav"
        render_focus(playback_wav, target_path, activity, focus_path)
        published_people.append(
            replace(
                person,
                activity=activity,
                enrollment_audio_path=enrollment.path,
                voice_status="ready",
            )
        )
        audio_tracks.append(
            AudioTrack(
                f"focus-{person.speaker_id}",
                f"Person {person_index}",
                focus_path,
                person.speaker_id,
            )
        )
        extraction_index += 1
        reporter.update(
            "targets",
            extraction_index / max(len(extractable_people), 1),
            f"Built focus audio for {person.speaker_id}",
        )

    _check_cancelled(token)
    if not extractable_people:
        reporter.update("targets", 1.0, "No reliable voice tracks were available")
    reporter.update("publish", 0.25, "Saving prepared video")
    processing = ProcessingMetadata(
        pipeline_version=PIPELINE_VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        model_hashes=component_set.model_hashes,
        artifact_hashes=_published_artifact_hashes(
            work_root,
            source,
            tracklets,
            published_people,
            audio_tracks,
        ),
        journal_path=journal_path,
    )
    project = PreparedProject(
        root=work_root,
        source_video=source,
        duration_seconds=info.duration_seconds,
        speakers=tuple(published_people),
        audio_tracks=tuple(audio_tracks),
        tracklets=tracklets,
        processing=processing,
        version=2,
    )
    save_manifest(project)
    if final_root.exists():
        raise RuntimeError(f"Completed project already exists: {final_root}")
    work_root.rename(final_root)
    reporter.finish()
    completed = load_project(final_root / "manifest.json")
    validate_project_media(completed)
    return completed


def _check_cancelled(token: CancellationToken) -> None:
    if token.is_cancelled():
        raise PipelineCancelled("Processing was cancelled; completed work can be resumed")


@contextmanager
def _processing_lock(output_root: Path):
    lock_path = output_root / ".selective-hearing.lock"
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as error:
        raise PipelineBusyError("The project folder has an unsafe processing lock") from error
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise PipelineBusyError(
                "Another video is already being processed in this project folder"
            ) from error
        yield
    finally:
        os.close(descriptor)


def _validate_workspace_path(output_root: Path, path: Path) -> None:
    root = output_root.resolve()
    if path.is_symlink():
        raise RuntimeError(f"Refusing unsafe project workspace symlink: {path}")
    try:
        path.parent.resolve().relative_to(root)
        if path.exists():
            path.resolve().relative_to(root)
    except ValueError as error:
        raise RuntimeError("Project workspace must stay inside the output folder") from error


def _read_mono(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if sample_rate != 16_000 or np.asarray(audio).ndim != 1:
        raise RuntimeError("Enrollment audio must be 16 kHz mono")
    return np.asarray(audio, dtype=np.float32)


def _write_tracklets_cache(path: Path, root: Path, tracklets) -> None:
    payload = {
        "tracklets": [
            {
                "tracklet_id": item.tracklet_id,
                "scene_index": item.scene_index,
                "observations": [
                    [
                        observation.time_seconds,
                        observation.box.x,
                        observation.box.y,
                        observation.box.width,
                        observation.box.height,
                    ]
                    for observation in item.observations
                ],
                "mouth_video": str(item.mouth_video_path.resolve().relative_to(root)),
                "embedding": list(item.representative_embedding),
                "thumbnail": None
                if item.thumbnail_path is None
                else str(item.thumbnail_path.resolve().relative_to(root)),
                "quality": item.quality_score,
            }
            for item in tracklets
        ]
    }
    _atomic_json(path, payload)


def _load_tracklets_cache(path: Path, root: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_tracklets = payload["tracklets"]
    if not isinstance(raw_tracklets, list) or not raw_tracklets:
        raise ValueError("tracklet cache is empty")
    result = []
    for raw in raw_tracklets:
        mouth = _cache_path(root, raw["mouth_video"])
        thumbnail = (
            None if raw.get("thumbnail") is None else _cache_path(root, raw["thumbnail"])
        )
        result.append(
            FaceTracklet(
                str(raw["tracklet_id"]),
                int(raw["scene_index"]),
                tuple(
                    FaceObservation(
                        float(values[0]),
                        FaceBox(*(float(value) for value in values[1:])),
                    )
                    for values in raw["observations"]
                ),
                mouth,
                representative_embedding=tuple(float(value) for value in raw["embedding"]),
                thumbnail_path=thumbnail,
                quality_score=float(raw["quality"]),
            )
        )
    return tuple(result)


def _cache_path(root: Path, value) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("cache path is invalid")
    candidate = (root / value).resolve()
    candidate.relative_to(root.resolve())
    if not candidate.is_file():
        raise ValueError("cache artifact is missing")
    return candidate


def _enrollment_evidence_hash(person, tracklets, score_hashes) -> str:
    payload = {
        "person": person.speaker_id,
        "target_tracklet_ids": list(person.tracklet_ids),
        "evidence_tracklets": [
            {
                "tracklet_id": tracklet.tracklet_id,
                "tracklet": _tracklet_hash(tracklet),
                "scores": score_hashes[tracklet.tracklet_id],
            }
            for tracklet in sorted(tracklets, key=lambda item: item.tracklet_id)
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _select_enrollment_tracklets(
    person,
    tracklets: Sequence[FaceTracklet],
    *,
    target_seconds: float = 30.0,
) -> Tuple[FaceTracklet, ...]:
    if not np.isfinite(target_seconds) or target_seconds <= 0:
        raise ValueError("enrollment evidence duration must be positive and finite")
    by_id = {item.tracklet_id: item for item in tracklets}
    try:
        candidates = [by_id[tracklet_id] for tracklet_id in person.tracklet_ids]
    except KeyError as error:
        raise ValueError("person references an unknown tracklet") from error
    candidates.sort(key=_tracklet_time_key)
    if not candidates:
        return ()
    if sum(_tracklet_duration(item) for item in candidates) <= target_seconds:
        return tuple(candidates)

    timeline_start = candidates[0].observations[0].time_seconds
    timeline_end = max(item.observations[-1].time_seconds for item in candidates)
    timeline_width = max(timeline_end - timeline_start, 1e-9)
    buckets = [[] for _ in range(3)]
    for tracklet in candidates:
        position = (tracklet.observations[0].time_seconds - timeline_start) / timeline_width
        buckets[min(int(position * len(buckets)), len(buckets) - 1)].append(tracklet)

    selected = []
    selected_ids = set()
    selected_seconds = 0.0
    for bucket in buckets:
        if not bucket or selected_seconds >= target_seconds:
            continue
        best = max(
            bucket,
            key=lambda item: (
                item.quality_score,
                _tracklet_duration(item),
                -item.observations[0].time_seconds,
                item.tracklet_id,
            ),
        )
        selected.append(best)
        selected_ids.add(best.tracklet_id)
        selected_seconds += _tracklet_duration(best)

    remaining = sorted(
        (item for item in candidates if item.tracklet_id not in selected_ids),
        key=lambda item: (
            -item.quality_score,
            -_tracklet_duration(item),
            item.observations[0].time_seconds,
            item.tracklet_id,
        ),
    )
    for tracklet in remaining:
        if selected_seconds >= target_seconds:
            break
        selected.append(tracklet)
        selected_seconds += _tracklet_duration(tracklet)
    return tuple(sorted(selected, key=_tracklet_time_key))


def _enrollment_evidence_tracklets(
    target_tracklets: Sequence[FaceTracklet],
    all_tracklets: Sequence[FaceTracklet],
) -> Tuple[FaceTracklet, ...]:
    target_ids = {item.tracklet_id for item in target_tracklets}
    evidence = list(target_tracklets)
    evidence.extend(
        tracklet
        for tracklet in all_tracklets
        if tracklet.tracklet_id not in target_ids
        and any(_tracklets_overlap(tracklet, target) for target in target_tracklets)
    )
    return tuple(
        sorted(
            evidence,
            key=lambda item: (
                item.tracklet_id not in target_ids,
                *_tracklet_time_key(item),
            ),
        )
    )


def _tracklet_duration(tracklet: FaceTracklet) -> float:
    return (
        tracklet.observations[-1].time_seconds
        - tracklet.observations[0].time_seconds
        + 1 / 25
    )


def _tracklet_time_key(tracklet: FaceTracklet) -> tuple:
    return tracklet.observations[0].time_seconds, tracklet.tracklet_id


def _tracklets_overlap(first: FaceTracklet, second: FaceTracklet) -> bool:
    return max(
        first.observations[0].time_seconds,
        second.observations[0].time_seconds,
    ) <= min(
        first.observations[-1].time_seconds,
        second.observations[-1].time_seconds,
    )


def _enrollment_payload(enrollment: VoiceEnrollment) -> dict:
    return {
        "status": "ready",
        "person_id": enrollment.person_id,
        "embedding": list(enrollment.embedding),
        "source_ranges": [
            [item.start_seconds, item.end_seconds] for item in enrollment.source_ranges
        ],
        "duration_seconds": enrollment.duration_seconds,
        "diagnostics": dict(enrollment.diagnostics),
    }


def _reusable_enrollment(
    journal,
    key,
    inputs,
    wav_path: Path,
    cache_path: Path,
):
    record = journal.get(key)
    if not (
        journal.is_reusable(key, inputs=inputs)
        and record is not None
        and cache_path.is_file()
        and dict(record.outputs).get("cache") == sha256_file(cache_path)
    ):
        return _NOT_REUSABLE
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload["status"] == "unavailable":
            return None
        if payload["status"] != "ready":
            return _NOT_REUSABLE
        if not wav_path.is_file() or dict(record.outputs).get("wav") != sha256_file(wav_path):
            return _NOT_REUSABLE
        info = sf.info(wav_path)
        duration = float(payload["duration_seconds"])
        if (
            info.samplerate != 16_000
            or info.channels != 1
            or abs(info.frames / 16_000 - duration) > 1 / 16_000
        ):
            return _NOT_REUSABLE
        return VoiceEnrollment(
            str(payload["person_id"]),
            wav_path,
            cache_path,
            tuple(float(value) for value in payload["embedding"]),
            tuple(TimeRange(float(item[0]), float(item[1])) for item in payload["source_ranges"]),
            duration,
            tuple(sorted((str(name), str(value)) for name, value in payload["diagnostics"].items())),
        )
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return _NOT_REUSABLE


def _write_enrollment_cache(path: Path, payload: dict) -> None:
    _atomic_json(path, payload)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
        encoding="utf-8",
    ) as temporary:
        json.dump(payload, temporary, indent=2, sort_keys=True, allow_nan=False)
        temporary.write("\n")
        temporary.flush()
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _validate_target_identity(
    target_path: Path,
    activity,
    enrollment_embedding,
    speaker_embedder,
    other_embeddings,
) -> None:
    if not activity:
        raise TargetValidationError("Extracted target contains no speech")
    windows = []
    with sf.SoundFile(target_path) as source:
        if source.samplerate != 16_000 or source.channels != 1:
            raise TargetValidationError("Extracted target has an invalid format")
        candidates = []
        for item in activity:
            start = min(max(round(item.start_seconds * 16_000), 0), len(source))
            end = min(max(round(item.end_seconds * 16_000), 0), len(source))
            while start < end:
                window_end = min(start + 16_000, end)
                if window_end - start >= 512:
                    candidates.append((start, window_end))
                start = window_end
        if len(candidates) > 10:
            indices = np.linspace(0, len(candidates) - 1, 10, dtype=int)
            candidates = [candidates[index] for index in indices]
        for start, end in candidates:
            source.seek(start)
            windows.append(source.read(end - start, dtype="float32", always_2d=False))
    if not windows:
        raise TargetValidationError("Extracted target contains no speech")
    own_similarities = []
    competing = 0
    for speech in windows:
        speech = np.asarray(speech, dtype=np.float32)
        if not np.all(np.isfinite(speech)) or float(np.sqrt(np.mean(speech**2))) < 1e-4:
            raise TargetValidationError("Extracted target is silent or invalid")
        extracted_embedding = speaker_embedder.speaker_embedding(speech)
        own_similarity = _embedding_cosine(extracted_embedding, enrollment_embedding)
        own_similarities.append(own_similarity)
        if other_embeddings and max(
            _embedding_cosine(extracted_embedding, other) for other in other_embeddings
        ) >= own_similarity:
            competing += 1
    similarities = np.asarray(own_similarities, dtype=np.float32)
    if float(np.median(similarities)) < 0.50 or float(np.quantile(similarities, 0.20)) < 0.35:
        raise TargetValidationError("Extracted target identity drifts from its enrollment")
    competing_limit = 1 if len(windows) <= 4 else 2
    if competing >= competing_limit:
        raise TargetValidationError("Extracted target matches another enrolled person")


def _embedding_cosine(first, second) -> float:
    first_array = np.asarray(first, dtype=np.float32).reshape(-1)
    second_array = np.asarray(second, dtype=np.float32).reshape(-1)
    if first_array.shape != second_array.shape or not len(first_array):
        raise TargetValidationError("Speaker embeddings have incompatible shapes")
    if not np.all(np.isfinite(first_array)) or not np.all(np.isfinite(second_array)):
        raise TargetValidationError("Speaker embedding is invalid")
    first_norm = float(np.linalg.norm(first_array))
    second_norm = float(np.linalg.norm(second_array))
    if first_norm <= 1e-12 or second_norm <= 1e-12:
        raise TargetValidationError("Speaker embedding is invalid")
    return float(np.dot(first_array, second_array) / (first_norm * second_norm))


def _hash_mapping(values: Sequence[Tuple[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(dict(values), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _pipeline_implementation_hash(
    components: Optional[PipelineComponents],
) -> str:
    digest = hashlib.sha256()
    package_root = Path(__file__).resolve().parent
    for path in sorted(package_root.rglob("*.py")):
        digest.update(path.relative_to(package_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    if components is not None:
        implementations = (
            ("tracker", components.tracker),
            ("merger", components.merger),
            ("active_scorer", components.active_scorer),
            ("enrollment_builder", components.enrollment_builder),
            ("target_engine", components.target_engine),
            ("activity_detector", components.activity_detector),
        )
        for name, implementation in implementations:
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(_implementation_source(implementation))
            digest.update(b"\0")
            digest.update(
                json.dumps(
                    _component_configuration(implementation),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            digest.update(b"\0")
    return digest.hexdigest()


def _pipeline_implementation_hash_v3(components: DiarizationPipelineComponents) -> str:
    digest = hashlib.sha256()
    for name, implementation in (
        ("pipeline", _prepare_video_diarization),
        ("tracker", components.tracker),
        ("merger", components.merger),
        ("diarizer", components.diarizer),
        ("active_scorer", components.active_scorer),
        ("overlap_extractor", components.overlap_extractor),
    ):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            b"none" if implementation is None else _implementation_source(implementation)
        )
        digest.update(b"\0")
    for implementation in (
        recovery_policy.RecoveryQuality,
        candidate_quality,
        plausible_speaker_count,
        rank_association_people,
        retry_speaker_counts,
        recovery_policy._ranked_people,
    ):
        digest.update(_implementation_source(implementation))
        digest.update(b"\0")
    digest.update(repr(components.association_config).encode("utf-8"))
    digest.update(repr(components.enrollment_minimum_seconds).encode("ascii"))
    return digest.hexdigest()


def _implementation_source_hash(value: object) -> str:
    return hashlib.sha256(_implementation_source(value)).hexdigest()


def _implementation_source(implementation: object) -> bytes:
    target = implementation if inspect.isfunction(implementation) else type(implementation)
    identity = f"{target.__module__}.{target.__qualname__}"
    try:
        source = inspect.getsource(target)
    except (OSError, TypeError):
        call = implementation if inspect.isfunction(implementation) else getattr(
            implementation, "__call__", None
        )
        code = getattr(call, "__code__", None)
        source = code.co_code.hex() if code is not None else identity
    return f"{identity}\n{source}".encode("utf-8")


def _component_configuration(value: object, depth: int = 0):
    if depth > 5:
        return f"{type(value).__module__}.{type(value).__qualname__}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, (tuple, list)):
        return [_component_configuration(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            str(name): _component_configuration(item, depth + 1)
            for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if inspect.isfunction(value):
        closure = []
        for cell in value.__closure__ or ():
            try:
                closure.append(_component_configuration(cell.cell_contents, depth + 1))
            except ValueError:
                closure.append("<empty>")
        return {
            "callable": f"{value.__module__}.{value.__qualname__}",
            "closure": closure,
            "defaults": _component_configuration(value.__defaults__ or (), depth + 1),
        }
    configuration = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
    try:
        parameters = inspect.signature(type(value).__init__).parameters.values()
    except (TypeError, ValueError):
        return configuration
    for parameter in parameters:
        if parameter.name == "self" or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if hasattr(value, parameter.name):
            configuration[parameter.name] = _component_configuration(
                getattr(value, parameter.name), depth + 1
            )
    return configuration


def _model_hash(values: Sequence[Tuple[str, str]], preferred: str) -> str:
    mapping = dict(values)
    if preferred in mapping:
        return mapping[preferred]
    if mapping:
        return next(iter(mapping.values()))
    raise RuntimeError("Pipeline model hashes are missing")


def _tracklet_hash(tracklet) -> str:
    payload = {
        "id": tracklet.tracklet_id,
        "scene": tracklet.scene_index,
        "observations": [
            [
                item.time_seconds,
                item.box.x,
                item.box.y,
                item.box.width,
                item.box.height,
            ]
            for item in tracklet.observations
        ],
        "embedding": list(tracklet.representative_embedding),
        "mouth_video": sha256_file(tracklet.mouth_video_path),
        "thumbnail": None
        if tracklet.thumbnail_path is None
        else sha256_file(tracklet.thumbnail_path),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _tracklet_summary_hash(tracklets) -> str:
    return hashlib.sha256(
        "".join(_tracklet_hash(item) for item in tracklets).encode("ascii")
    ).hexdigest()


def _published_artifact_hashes(
    root: Path,
    source: Path,
    tracklets,
    speakers,
    audio_tracks,
    *,
    extra_paths: Sequence[Path] = (),
) -> Tuple[Tuple[str, str], ...]:
    paths = [source]
    for tracklet in tracklets:
        paths.append(tracklet.mouth_video_path)
        if tracklet.thumbnail_path is not None:
            paths.append(tracklet.thumbnail_path)
    for speaker in speakers:
        paths.append(speaker.mouth_video_path)
        if speaker.thumbnail_path is not None:
            paths.append(speaker.thumbnail_path)
        if speaker.enrollment_audio_path is not None:
            paths.append(speaker.enrollment_audio_path)
    paths.extend(track.path for track in audio_tracks)
    paths.extend(extra_paths)
    unique_paths = dict.fromkeys(path.resolve() for path in paths)
    return tuple(
        sorted(
            (
                str(path.relative_to(root.resolve())),
                sha256_file(path),
            )
            for path in unique_paths
        )
    )


def _error_message(error: Exception) -> str:
    return str(error).strip() or error.__class__.__name__


def _diarization_payload(diarization: Diarization) -> dict:
    return {
        "schema_version": 1,
        "engine": diarization.engine,
        "engine_version": diarization.engine_version,
        "duration_seconds": diarization.duration_seconds,
        "processing_seconds": diarization.processing_seconds,
        "speakers": list(diarization.speaker_ids),
        "segments": [
            {
                "speaker_id": item.speaker_id,
                "start_seconds": item.start_seconds,
                "end_seconds": item.end_seconds,
            }
            for item in diarization.segments
        ],
    }


def _complete_associations(
    people: Sequence[SpeakerTrack],
    partial: Sequence[FaceVoiceAssociation],
) -> Tuple[FaceVoiceAssociation, ...]:
    by_person = {item.person_id: item for item in partial}
    return tuple(
        by_person.get(
            person.speaker_id,
            FaceVoiceAssociation(
                person.speaker_id,
                None,
                "unavailable",
                "not-evaluated",
                0.0,
                0.0,
                0.0,
                0.0,
            ),
        )
        for person in people
    )


def _speaker_activity(
    diarization: Diarization,
    speaker_id: str | None,
) -> Tuple[TimeRange, ...]:
    if speaker_id is None:
        return ()
    ranges = sorted(
        (
            TimeRange(item.start_seconds, item.end_seconds)
            for item in diarization.segments
            if item.speaker_id == speaker_id
        ),
        key=lambda item: item.start_seconds,
    )
    merged = []
    for item in ranges:
        if merged and item.start_seconds <= merged[-1].end_seconds + 0.1:
            merged[-1] = TimeRange(
                merged[-1].start_seconds,
                max(merged[-1].end_seconds, item.end_seconds),
            )
        else:
            merged.append(item)
    return tuple(merged)
