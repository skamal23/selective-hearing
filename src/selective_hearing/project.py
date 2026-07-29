from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .domain import (
    AudioTrack,
    FaceBox,
    FaceObservation,
    FaceTracklet,
    PreparedProject,
    ProcessingMetadata,
    SpeakerTrack,
    TimeRange,
    VideoInfo,
)


class InvalidProjectError(ValueError):
    pass


def validate_project_media(project: PreparedProject) -> None:
    from .assets import sha256_file

    if project.processing is not None and project.processing.artifact_hashes:
        artifact_hashes = dict(project.processing.artifact_hashes)
        expected_paths = {
            _relative_path(project.root, path) for path in _project_media_paths(project)
        }
        actual_paths = set(artifact_hashes)
        if expected_paths != actual_paths:
            missing = expected_paths - actual_paths
            unexpected = actual_paths - expected_paths
            detail = (
                f"missing {sorted(missing)[0]}"
                if missing
                else f"unexpected {sorted(unexpected)[0]}"
            )
            raise InvalidProjectError(
                f"Project integrity metadata does not match its media: {detail}"
            )
        for relative_path, expected_hash in artifact_hashes.items():
            artifact = _project_path(project.root, relative_path)
            if sha256_file(artifact) != expected_hash:
                raise InvalidProjectError(
                    f"Project artifact failed its integrity check: {relative_path}"
                )

    _validate_project_headers(project, scan_audio=True)


def validate_project_media_quick(project: PreparedProject) -> VideoInfo:
    for path in _project_media_paths(project):
        _relative_path(project.root, path)
        if not path.is_file():
            raise InvalidProjectError(f"Required project file does not exist: {path}")
    return _validate_project_headers(project, scan_audio=False)


def _validate_project_headers(project: PreparedProject, *, scan_audio: bool) -> VideoInfo:
    import numpy as np
    import soundfile as sf

    from .media import InvalidVideoError, probe_video

    try:
        video = probe_video(project.source_video)
    except InvalidVideoError as error:
        raise InvalidProjectError(f"Project video could not be read: {error}") from error
    if abs(video.duration_seconds - project.duration_seconds) > 0.12:
        raise InvalidProjectError("Project video duration does not match its manifest")
    if not project.audio_tracks:
        raise InvalidProjectError("Project must contain at least one audio track")
    expected_frames = round(project.duration_seconds * 48_000)
    for track in project.audio_tracks:
        try:
            info = sf.info(track.path)
        except (RuntimeError, OSError) as error:
            raise InvalidProjectError(
                f"Audio track could not be read: {track.path.name}"
            ) from error
        if project.version >= 2:
            if info.samplerate != 48_000 or info.channels != 2:
                raise InvalidProjectError(
                    f"Audio track has an unsupported format: {track.path.name}"
                )
            if info.frames != expected_frames:
                raise InvalidProjectError(
                    f"Audio track duration does not match the project: {track.path.name}"
                )
        elif info.samplerate <= 0 or info.channels <= 0 or abs(
            info.frames / info.samplerate - project.duration_seconds
        ) > 0.12:
            raise InvalidProjectError(
                f"Audio track duration does not match the project: {track.path.name}"
            )
        if scan_audio:
            try:
                with sf.SoundFile(track.path) as source:
                    while len(block := source.read(10 * 48_000, dtype="float32", always_2d=True)):
                        if not np.all(np.isfinite(block)):
                            raise InvalidProjectError(
                                f"Audio track contains invalid samples: {track.path.name}"
                            )
            except InvalidProjectError:
                raise
            except (RuntimeError, OSError) as error:
                raise InvalidProjectError(
                    f"Audio track could not be read: {track.path.name}"
                ) from error
    return video


def _relative_path(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError as error:
        raise InvalidProjectError("All project files must be inside the project folder") from error


def _project_path(root: Path, value: object, *, must_exist: bool = True) -> Path:
    if not isinstance(value, str) or not value:
        raise InvalidProjectError("Project paths must be non-empty strings")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise InvalidProjectError("All project files must be inside the project folder") from error
    if must_exist and not candidate.is_file():
        raise InvalidProjectError(f"Required project file does not exist: {candidate}")
    return candidate


def _optional_relative_path(root: Path, path: Optional[Path]) -> Optional[str]:
    return None if path is None else _relative_path(root, path)


def _optional_project_path(root: Path, value: object) -> Optional[Path]:
    return None if value is None else _project_path(root, value)


def _observation_payload(observations: Iterable[FaceObservation]) -> list:
    return [
        {
            "time_seconds": item.time_seconds,
            "box": [item.box.x, item.box.y, item.box.width, item.box.height],
        }
        for item in observations
    ]


def save_manifest(project: PreparedProject) -> Path:
    root = project.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "version": project.version,
        "source_video": _relative_path(root, project.source_video),
        "duration_seconds": project.duration_seconds,
        "tracklets": [
            {
                "tracklet_id": tracklet.tracklet_id,
                "scene_index": tracklet.scene_index,
                "mouth_video": _relative_path(root, tracklet.mouth_video_path),
                "observations": _observation_payload(tracklet.observations),
                "representative_embedding": list(tracklet.representative_embedding),
                "thumbnail": _optional_relative_path(root, tracklet.thumbnail_path),
                "quality_score": tracklet.quality_score,
            }
            for tracklet in project.tracklets
        ],
        "speakers": [
            {
                "speaker_id": speaker.speaker_id,
                "mouth_video": _relative_path(root, speaker.mouth_video_path),
                "observations": _observation_payload(speaker.observations),
                "tracklet_ids": list(speaker.tracklet_ids),
                "activity": [
                    [item.start_seconds, item.end_seconds] for item in speaker.activity
                ],
                "thumbnail": _optional_relative_path(root, speaker.thumbnail_path),
                "enrollment_audio": _optional_relative_path(
                    root, speaker.enrollment_audio_path
                ),
                "voice_status": speaker.voice_status,
                "identity_confidence": speaker.identity_confidence,
                "audio_speaker_id": speaker.audio_speaker_id,
                "association_evidence_seconds": speaker.association_evidence_seconds,
                "association_purity": speaker.association_purity,
                "association_margin": speaker.association_margin,
                "association_reason": speaker.association_reason,
            }
            for speaker in project.speakers
        ],
        "audio_tracks": [
            {
                "track_id": track.track_id,
                "label": track.label,
                "path": _relative_path(root, track.path),
                "speaker_id": track.speaker_id,
            }
            for track in project.audio_tracks
        ],
        "processing": _processing_payload(root, project.processing),
        "diarization": _optional_relative_path(root, project.diarization_path),
    }
    manifest = root / "manifest.json"
    temporary = root / ".manifest.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    return manifest


def load_project(manifest: Path) -> PreparedProject:
    manifest = manifest.expanduser().resolve()
    root = manifest.parent
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise InvalidProjectError("Project manifest must be an object")
        version = payload.get("version")
        if isinstance(version, bool) or version not in (1, 2, 3):
            raise InvalidProjectError("Unsupported project version")
        duration = float(payload["duration_seconds"])
        if not math.isfinite(duration) or duration <= 0:
            raise InvalidProjectError("Project duration must be finite and positive")
        speakers = tuple(
            _parse_speaker(root, item, version=version) for item in payload["speakers"]
        )
        audio_tracks = tuple(_parse_audio_track(root, item) for item in payload["audio_tracks"])
        source_video = _project_path(root, payload["source_video"])
        tracklets = (
            tuple(_parse_tracklet(root, item) for item in payload["tracklets"])
            if version >= 2
            else ()
        )
        processing = (
            _parse_processing(root, payload.get("processing")) if version >= 2 else None
        )
        _validate_unique_ids(speakers, tracklets, audio_tracks)
        _validate_references(speakers, tracklets, audio_tracks)
    except InvalidProjectError:
        raise
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise InvalidProjectError(f"Invalid prepared project: {manifest}") from error

    return PreparedProject(
        root=root,
        source_video=source_video,
        duration_seconds=duration,
        speakers=speakers,
        audio_tracks=audio_tracks,
        tracklets=tracklets,
        processing=processing,
        diarization_path=(
            _optional_project_path(root, payload.get("diarization"))
            if version >= 3
            else None
        ),
        version=version,
    )


def _parse_observations(item: object) -> tuple:
    if not isinstance(item, list):
        raise InvalidProjectError("Face observations must be a list")
    observations = []
    for raw in item:
        if not isinstance(raw, dict):
            raise InvalidProjectError("Face observations must be objects")
        box_values = raw["box"]
        if not isinstance(box_values, list) or len(box_values) != 4:
            raise InvalidProjectError("Face boxes require four normalized values")
        observations.append(
            FaceObservation(float(raw["time_seconds"]), FaceBox(*(float(v) for v in box_values)))
        )
    return tuple(observations)


def _parse_speaker(root: Path, item: object, *, version: int) -> SpeakerTrack:
    if not isinstance(item, dict):
        raise InvalidProjectError("Speaker entries must be objects")
    activity = ()
    if version >= 2:
        raw_activity = item["activity"]
        if not isinstance(raw_activity, list):
            raise InvalidProjectError("Speaker activity must be a list")
        activity = tuple(_parse_time_range(value) for value in raw_activity)
    return SpeakerTrack(
        speaker_id=str(item["speaker_id"]),
        observations=_parse_observations(item["observations"]),
        mouth_video_path=_project_path(root, item["mouth_video"]),
        tracklet_ids=tuple(str(value) for value in item["tracklet_ids"])
        if version >= 2
        else (),
        activity=activity,
        thumbnail_path=_optional_project_path(root, item.get("thumbnail"))
        if version >= 2
        else None,
        enrollment_audio_path=_optional_project_path(root, item.get("enrollment_audio"))
        if version >= 2
        else None,
        voice_status=str(item["voice_status"]) if version >= 2 else "legacy",
        identity_confidence=(
            None
            if version == 1 or item.get("identity_confidence") is None
            else float(item["identity_confidence"])
        ),
        audio_speaker_id=(
            None if version < 3 or item.get("audio_speaker_id") is None else str(item["audio_speaker_id"])
        ),
        association_evidence_seconds=(
            float(item.get("association_evidence_seconds", 0.0)) if version >= 3 else 0.0
        ),
        association_purity=float(item.get("association_purity", 0.0)) if version >= 3 else 0.0,
        association_margin=float(item.get("association_margin", 0.0)) if version >= 3 else 0.0,
        association_reason=(
            None if version < 3 or item.get("association_reason") is None else str(item["association_reason"])
        ),
    )


def _parse_tracklet(root: Path, item: object) -> FaceTracklet:
    if not isinstance(item, dict):
        raise InvalidProjectError("Tracklet entries must be objects")
    scene_index = item["scene_index"]
    if isinstance(scene_index, bool) or not isinstance(scene_index, int):
        raise InvalidProjectError("Scene index must be an integer")
    return FaceTracklet(
        tracklet_id=str(item["tracklet_id"]),
        scene_index=scene_index,
        observations=_parse_observations(item["observations"]),
        mouth_video_path=_project_path(root, item["mouth_video"]),
        representative_embedding=tuple(
            float(value) for value in item.get("representative_embedding", [])
        ),
        thumbnail_path=_optional_project_path(root, item.get("thumbnail")),
        quality_score=float(item.get("quality_score", 0.0)),
    )


def _parse_time_range(item: object) -> TimeRange:
    if not isinstance(item, list) or len(item) != 2:
        raise InvalidProjectError("Activity ranges require start and end values")
    return TimeRange(float(item[0]), float(item[1]))


def _parse_audio_track(root: Path, item: object) -> AudioTrack:
    if not isinstance(item, dict):
        raise InvalidProjectError("Audio track entries must be objects")
    speaker_id = item.get("speaker_id")
    return AudioTrack(
        track_id=str(item["track_id"]),
        label=str(item["label"]),
        path=_project_path(root, item["path"]),
        speaker_id=None if speaker_id is None else str(speaker_id),
    )


def _processing_payload(
    root: Path,
    processing: Optional[ProcessingMetadata],
) -> Optional[dict]:
    if processing is None:
        return None
    return {
        "pipeline_version": processing.pipeline_version,
        "created_at_utc": processing.created_at_utc,
        "model_hashes": dict(processing.model_hashes),
        "artifact_hashes": dict(processing.artifact_hashes),
        "journal": _optional_relative_path(root, processing.journal_path),
    }


def _parse_processing(root: Path, item: object) -> Optional[ProcessingMetadata]:
    if item is None:
        return None
    if not isinstance(item, dict):
        raise InvalidProjectError("Processing metadata must be an object")
    hashes = item["model_hashes"]
    if not isinstance(hashes, dict):
        raise InvalidProjectError("Model hashes must be an object")
    artifact_hashes = item.get("artifact_hashes", {})
    if not isinstance(artifact_hashes, dict):
        raise InvalidProjectError("Artifact hashes must be an object")
    return ProcessingMetadata(
        pipeline_version=str(item["pipeline_version"]),
        created_at_utc=str(item["created_at_utc"]),
        model_hashes=tuple((str(name), str(digest)) for name, digest in hashes.items()),
        artifact_hashes=tuple(
            (str(path), str(digest)) for path, digest in artifact_hashes.items()
        ),
        journal_path=_optional_project_path(root, item.get("journal")),
    )


def _project_media_paths(project: PreparedProject) -> tuple[Path, ...]:
    paths = [project.source_video]
    for tracklet in project.tracklets:
        paths.append(tracklet.mouth_video_path)
        if tracklet.thumbnail_path is not None:
            paths.append(tracklet.thumbnail_path)
    for speaker in project.speakers:
        paths.append(speaker.mouth_video_path)
        if speaker.thumbnail_path is not None:
            paths.append(speaker.thumbnail_path)
        if speaker.enrollment_audio_path is not None:
            paths.append(speaker.enrollment_audio_path)
    if project.diarization_path is not None:
        paths.append(project.diarization_path)
    paths.extend(track.path for track in project.audio_tracks)
    return tuple(dict.fromkeys(path.resolve() for path in paths))


def _validate_unique_ids(speakers, tracklets, audio_tracks) -> None:
    groups = (
        ("speaker", [item.speaker_id for item in speakers]),
        ("tracklet", [item.tracklet_id for item in tracklets]),
        ("audio track", [item.track_id for item in audio_tracks]),
    )
    for label, values in groups:
        if len(values) != len(set(values)):
            raise InvalidProjectError(f"Duplicate {label} ID")


def _validate_references(speakers, tracklets, audio_tracks) -> None:
    speaker_ids = {item.speaker_id for item in speakers}
    tracklet_ids = {item.tracklet_id for item in tracklets}
    for speaker in speakers:
        unknown = set(speaker.tracklet_ids) - tracklet_ids
        if unknown:
            raise InvalidProjectError(f"Speaker references unknown tracklet: {sorted(unknown)[0]}")
    for track in audio_tracks:
        if track.speaker_id is not None and track.speaker_id not in speaker_ids:
            raise InvalidProjectError(f"Audio track references unknown speaker: {track.speaker_id}")
