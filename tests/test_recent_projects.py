import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.domain import (
    AudioTrack,
    PreparedProject,
    ProcessingMetadata,
    SpeakerTrack,
)
from selective_hearing.project import (
    InvalidProjectError,
    save_manifest,
    validate_project_media_quick,
)
from selective_hearing.recent_projects import (
    discover_recent_projects,
    remember_recent,
)


def test_discovery_prefers_history_then_uses_newest_completed_projects(
    tmp_path: Path,
) -> None:
    manifests = []
    for index in range(5):
        manifest = _project(
            tmp_path / f"clip-{index}-aaaaaaaaaaaa-v3-bbbbbbbb-prepared",
            ready_voices=index % 3 + 1,
        )
        os.utime(manifest, ns=(index + 1, index + 1))
        manifests.append(manifest)

    recent = discover_recent_projects(
        tmp_path,
        (manifests[1], manifests[1], tmp_path / "missing.json"),
        limit=4,
    )

    assert [item.manifest_path for item in recent] == [
        manifests[1].resolve(),
        manifests[4].resolve(),
        manifests[3].resolve(),
        manifests[2].resolve(),
    ]
    assert recent[0].title == "Clip 1"
    assert recent[0].voice_count == 2
    assert recent[0].thumbnail_path is not None


def test_discovery_ignores_work_invalid_hidden_and_malformed_projects(
    tmp_path: Path,
) -> None:
    valid = _project(tmp_path / "valid-aaaaaaaaaaaa-v3-bbbbbbbb-prepared", ready_voices=1)
    for folder in (
        tmp_path / ".clip.work",
        tmp_path / ".clip.invalid-deadbeef",
        tmp_path / "not-prepared",
    ):
        folder.mkdir()
        (folder / "manifest.json").write_text("{}", encoding="utf-8")
    malformed = tmp_path / "broken-aaaaaaaaaaaa-v3-bbbbbbbb-prepared"
    malformed.mkdir()
    (malformed / "manifest.json").write_text("not-json", encoding="utf-8")

    recent = discover_recent_projects(tmp_path, (), limit=4)

    assert [item.manifest_path for item in recent] == [valid.resolve()]


def test_discovery_skips_projects_without_voices_and_cleans_legacy_titles(
    tmp_path: Path,
) -> None:
    unavailable = _project(tmp_path / "empty-prepared", ready_voices=0)
    useful = _project(
        tmp_path / "source-07cd19acb411-prepared",
        ready_voices=1,
    )

    recent = discover_recent_projects(tmp_path, (unavailable, useful), limit=4)

    assert [item.manifest_path for item in recent] == [useful.resolve()]
    assert recent[0].title == "Source"


def test_discovery_counts_legacy_speaker_tracks_without_voice_status(
    tmp_path: Path,
) -> None:
    legacy = _project(
        tmp_path / "selective-hearing-test-prepared",
        ready_voices=2,
        version=1,
        speaker_status="unavailable",
    )

    recent = discover_recent_projects(tmp_path, (legacy,), limit=4)

    assert recent[0].title == "Selective Hearing Test"
    assert recent[0].voice_count == 2


def test_remember_recent_moves_project_to_front_and_bounds_history(tmp_path: Path) -> None:
    paths = tuple(tmp_path / f"{index}.json" for index in range(5))

    remembered = remember_recent(paths, paths[3], limit=4)

    assert remembered == (paths[3].resolve(), paths[0].resolve(), paths[1].resolve(), paths[2].resolve())


def test_quick_validation_checks_headers_without_hashing_entire_project(
    sample_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio = tmp_path / "focus.wav"
    sf.write(audio, np.zeros((48_000, 2), dtype=np.float32), 48_000)
    project = PreparedProject(
        root=tmp_path,
        source_video=sample_video,
        duration_seconds=1.0,
        audio_tracks=(AudioTrack("original", "Original", audio),),
        processing=ProcessingMetadata(
            "v3-test",
            "2026-07-17T00:00:00Z",
            artifact_hashes=((sample_video.name, "0" * 64), (audio.name, "0" * 64)),
        ),
        version=3,
    )
    monkeypatch.setattr(
        "selective_hearing.assets.sha256_file",
        lambda path: (_ for _ in ()).throw(AssertionError("quick validation hashed a file")),
    )

    validate_project_media_quick(project)


def test_quick_validation_rejects_wrong_audio_format(sample_video: Path, tmp_path: Path) -> None:
    audio = tmp_path / "focus.wav"
    sf.write(audio, np.zeros((44_100, 1), dtype=np.float32), 44_100)
    project = PreparedProject(
        root=tmp_path,
        source_video=sample_video,
        duration_seconds=1.0,
        audio_tracks=(AudioTrack("original", "Original", audio),),
        version=3,
    )

    with pytest.raises(InvalidProjectError, match="unsupported format"):
        validate_project_media_quick(project)


def _project(
    root: Path,
    *,
    ready_voices: int,
    version: int = 3,
    speaker_status: str = "ready",
) -> Path:
    root.mkdir(parents=True)
    source = root / "source.mp4"
    original = root / "original.wav"
    source.touch()
    original.touch()
    speakers = []
    tracks = [AudioTrack("original", "Original", original)]
    for index in range(ready_voices):
        mouth = root / f"person-{index}.mp4"
        thumb = root / f"person-{index}.jpg"
        focus = root / f"person-{index}.wav"
        mouth.touch()
        thumb.touch()
        focus.touch()
        speaker_id = f"person-{index}"
        speakers.append(
            SpeakerTrack(
                speaker_id,
                (),
                mouth,
                thumbnail_path=thumb,
                voice_status=speaker_status,
            )
        )
        tracks.append(AudioTrack(f"focus-{index}", f"Person {index + 1}", focus, speaker_id))
    project = PreparedProject(
        root=root,
        source_video=source,
        duration_seconds=61.25,
        speakers=tuple(speakers),
        audio_tracks=tuple(tracks),
        version=version,
    )
    return save_manifest(project)
