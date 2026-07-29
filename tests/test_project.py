import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.domain import (
    AudioTrack,
    FaceBox,
    FaceObservation,
    FaceTracklet,
    PreparedProject,
    ProcessingMetadata,
    SpeakerTrack,
    TimeRange,
)
from selective_hearing.project import (
    InvalidProjectError,
    load_project,
    save_manifest,
    validate_project_media,
)


def test_manifest_round_trip_preserves_speakers_and_audio(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    mouth = tmp_path / "speaker-1-mouth.mp4"
    stem = tmp_path / "speaker-1.wav"
    for path in (source, mouth, stem):
        path.touch()
    project = PreparedProject(
        root=tmp_path,
        source_video=source,
        duration_seconds=2.5,
        speakers=(
            SpeakerTrack(
                speaker_id="speaker-1",
                mouth_video_path=mouth,
                observations=(
                    FaceObservation(0.0, FaceBox(0.1, 0.2, 0.3, 0.4)),
                    FaceObservation(0.04, FaceBox(0.11, 0.2, 0.3, 0.4)),
                ),
            ),
        ),
        audio_tracks=(AudioTrack("speaker-1", "Speaker 1", stem, "speaker-1"),),
    )

    manifest = save_manifest(project)
    loaded = load_project(manifest)

    assert loaded == project
    assert manifest == tmp_path / "manifest.json"


def test_manifest_v2_round_trip_preserves_persistent_identity_fields(tmp_path: Path) -> None:
    paths = {
        name: tmp_path / name
        for name in (
            "source.mp4",
            "tracklet.mp4",
            "person.mp4",
            "thumbnail.jpg",
            "enrollment.wav",
            "focus.wav",
            "journal.json",
        )
    }
    for path in paths.values():
        path.touch()
    observations = (
        FaceObservation(1.0, FaceBox(0.1, 0.2, 0.3, 0.4)),
        FaceObservation(1.04, FaceBox(0.11, 0.2, 0.3, 0.4)),
    )
    project = PreparedProject(
        root=tmp_path,
        source_video=paths["source.mp4"],
        duration_seconds=4.0,
        speakers=(
            SpeakerTrack(
                speaker_id="person-1",
                observations=observations,
                mouth_video_path=paths["person.mp4"],
                tracklet_ids=("tracklet-1",),
                activity=(TimeRange(1.0, 2.2),),
                thumbnail_path=paths["thumbnail.jpg"],
                enrollment_audio_path=paths["enrollment.wav"],
                voice_status="ready",
                identity_confidence=0.91,
            ),
        ),
        audio_tracks=(
            AudioTrack("focus-person-1", "Person 1", paths["focus.wav"], "person-1"),
        ),
        tracklets=(
            FaceTracklet(
                tracklet_id="tracklet-1",
                scene_index=2,
                observations=observations,
                mouth_video_path=paths["tracklet.mp4"],
            ),
        ),
        processing=ProcessingMetadata(
            pipeline_version="2",
            created_at_utc="2026-07-13T18:00:00Z",
            model_hashes=(("sface", "ab" * 32),),
            journal_path=paths["journal.json"],
        ),
    )

    loaded = load_project(save_manifest(project))

    assert loaded == project
    assert loaded.version == 2
    assert loaded.speakers[0].tracklet_ids == ("tracklet-1",)
    assert loaded.speakers[0].activity == (TimeRange(1.0, 2.2),)


def test_load_project_preserves_manifest_v1_compatibility(tmp_path: Path) -> None:
    for name in ("source.mp4", "mouth.mp4", "speaker.wav"):
        (tmp_path / name).touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "source_video": "source.mp4",
                "duration_seconds": 1.0,
                "speakers": [
                    {
                        "speaker_id": "speaker-1",
                        "mouth_video": "mouth.mp4",
                        "observations": [
                            {"time_seconds": 0.0, "box": [0.1, 0.1, 0.2, 0.2]}
                        ],
                    }
                ],
                "audio_tracks": [
                    {
                        "track_id": "speaker-1",
                        "label": "Speaker 1",
                        "path": "speaker.wav",
                        "speaker_id": "speaker-1",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_project(manifest)

    assert loaded.version == 1
    assert loaded.speakers[0].voice_status == "legacy"


def test_manifest_v3_round_trips_face_voice_mapping(tmp_path: Path) -> None:
    for name in ("source.mp4", "mouth.mp4", "thumb.jpg", "enrollment.wav", "focus.wav", "diarization.json"):
        (tmp_path / name).touch()
    speaker = SpeakerTrack(
        "person-1",
        (FaceObservation(0.0, FaceBox(0.1, 0.1, 0.2, 0.2)),),
        tmp_path / "mouth.mp4",
        activity=(TimeRange(0.0, 0.5),),
        thumbnail_path=tmp_path / "thumb.jpg",
        enrollment_audio_path=tmp_path / "enrollment.wav",
        voice_status="ready",
        audio_speaker_id="S2",
        association_evidence_seconds=4.25,
        association_purity=0.93,
        association_margin=0.81,
        association_reason="accepted",
    )
    project = PreparedProject(
        root=tmp_path,
        source_video=tmp_path / "source.mp4",
        duration_seconds=1.0,
        speakers=(speaker,),
        audio_tracks=(AudioTrack("focus-person-1", "Person 1", tmp_path / "focus.wav", "person-1"),),
        diarization_path=tmp_path / "diarization.json",
        version=3,
    )

    loaded = load_project(save_manifest(project))

    assert loaded == project
    assert loaded.speakers[0].audio_speaker_id == "S2"
    assert loaded.diarization_path == tmp_path / "diarization.json"


def test_load_project_rejects_path_outside_project(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        '{"version":1,"source_video":"../private.mp4","duration_seconds":1,'
        '"speakers":[],"audio_tracks":[]}',
        encoding="utf-8",
    )

    with pytest.raises(InvalidProjectError, match="inside"):
        load_project(manifest)


def test_face_box_rejects_coordinates_outside_video() -> None:
    with pytest.raises(ValueError, match="inside"):
        FaceBox(0.9, 0.1, 0.2, 0.2)


def test_time_range_rejects_non_finite_or_reversed_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        TimeRange(float("nan"), 1.0)
    with pytest.raises(ValueError, match="before"):
        TimeRange(1.0, 1.0)


def test_speaker_rejects_unsorted_observations_and_activity(tmp_path: Path) -> None:
    box = FaceBox(0.1, 0.1, 0.2, 0.2)
    with pytest.raises(ValueError, match="observations"):
        SpeakerTrack(
            "person-1",
            (FaceObservation(1.0, box), FaceObservation(0.5, box)),
            tmp_path / "mouth.mp4",
        )
    with pytest.raises(ValueError, match="activity"):
        SpeakerTrack(
            "person-1",
            (FaceObservation(0.5, box),),
            tmp_path / "mouth.mp4",
            activity=(TimeRange(2.0, 3.0), TimeRange(1.0, 1.5)),
        )


def test_speaker_rejects_unknown_voice_status(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="voice status"):
        SpeakerTrack("person-1", (), tmp_path / "mouth.mp4", voice_status="guessing")


@pytest.mark.parametrize("duplicate_field", ["speakers", "tracklets", "audio_tracks"])
def test_load_v2_rejects_duplicate_ids(tmp_path: Path, duplicate_field: str) -> None:
    payload = _minimal_v2_payload(tmp_path)
    payload[duplicate_field] = payload[duplicate_field] * 2
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InvalidProjectError, match="Duplicate"):
        load_project(manifest)


def test_load_v2_rejects_missing_required_file(tmp_path: Path) -> None:
    payload = _minimal_v2_payload(tmp_path)
    (tmp_path / "source.mp4").unlink()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InvalidProjectError, match="does not exist"):
        load_project(manifest)


def test_load_v2_rejects_non_finite_duration(tmp_path: Path) -> None:
    payload = _minimal_v2_payload(tmp_path)
    payload["duration_seconds"] = float("inf")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(InvalidProjectError, match="finite"):
        load_project(manifest)


def test_validate_project_media_rejects_wrong_audio_duration(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "short.wav"
    sf.write(audio, np.zeros((24_000, 2), dtype=np.float32), 48_000)
    project = PreparedProject(
        root=tmp_path,
        source_video=sample_video,
        duration_seconds=1.0,
        audio_tracks=(AudioTrack("original", "Original", audio),),
    )

    with pytest.raises(InvalidProjectError, match="duration"):
        validate_project_media(project)


def test_validate_project_media_rejects_unreadable_audio(
    sample_video: Path,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "broken.wav"
    audio.write_bytes(b"not audio")
    project = PreparedProject(
        root=tmp_path,
        source_video=sample_video,
        duration_seconds=1.0,
        audio_tracks=(AudioTrack("original", "Original", audio),),
    )

    with pytest.raises(InvalidProjectError, match="could not be read"):
        validate_project_media(project)


def _minimal_v2_payload(tmp_path: Path) -> dict:
    for name in ("source.mp4", "mouth.mp4", "tracklet.mp4", "focus.wav"):
        (tmp_path / name).touch()
    observation = {"time_seconds": 0.0, "box": [0.1, 0.1, 0.2, 0.2]}
    return {
        "version": 2,
        "source_video": "source.mp4",
        "duration_seconds": 1.0,
        "tracklets": [
            {
                "tracklet_id": "tracklet-1",
                "scene_index": 0,
                "mouth_video": "tracklet.mp4",
                "observations": [observation],
            }
        ],
        "speakers": [
            {
                "speaker_id": "person-1",
                "mouth_video": "mouth.mp4",
                "observations": [observation],
                "tracklet_ids": ["tracklet-1"],
                "activity": [[0.1, 0.5]],
                "thumbnail": None,
                "enrollment_audio": None,
                "voice_status": "ready",
                "identity_confidence": 0.9,
            }
        ],
        "audio_tracks": [
            {
                "track_id": "focus-person-1",
                "label": "Person 1",
                "path": "focus.wav",
                "speaker_id": "person-1",
            }
        ],
        "processing": None,
    }
