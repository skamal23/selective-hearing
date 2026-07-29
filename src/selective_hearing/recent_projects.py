from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .project import InvalidProjectError, load_project

_PROJECT_SUFFIX = re.compile(
    r"(?:-[0-9a-f]{12}(?:-v\d+-[0-9a-f]{8})?)?-prepared$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RecentProject:
    manifest_path: Path
    title: str
    duration_seconds: float
    voice_count: int
    thumbnail_path: Path | None
    modified_ns: int


def remember_recent(
    existing: Sequence[Path],
    manifest: Path,
    *,
    limit: int = 12,
) -> tuple[Path, ...]:
    current = manifest.expanduser().resolve()
    ordered = [current]
    for item in existing:
        resolved = item.expanduser().resolve()
        if resolved not in ordered:
            ordered.append(resolved)
    return tuple(ordered[: max(limit, 0)])


def discover_recent_projects(
    output_root: Path,
    preferred: Sequence[Path],
    *,
    limit: int = 4,
) -> tuple[RecentProject, ...]:
    root = output_root.expanduser().resolve()
    if limit <= 0 or not root.is_dir():
        return ()

    preferred_paths = _safe_unique_manifests(root, preferred)
    scanned = sorted(
        (
            path.resolve()
            for path in root.glob("*-prepared/manifest.json")
            if not path.parent.name.startswith(".")
        ),
        key=lambda path: path.stat().st_mtime_ns if path.is_file() else -1,
        reverse=True,
    )
    ordered = list(preferred_paths)
    ordered.extend(path for path in scanned if path not in ordered)

    projects = []
    for manifest in ordered:
        if len(projects) >= limit:
            break
        try:
            project = load_project(manifest)
            modified_ns = manifest.stat().st_mtime_ns
        except (InvalidProjectError, OSError, ValueError):
            continue
        voice_ids = {
            item.speaker_id
            for item in project.audio_tracks
            if item.speaker_id is not None
        }
        if project.version > 1:
            ready_ids = {
                item.speaker_id
                for item in project.speakers
                if item.voice_status == "ready"
            }
            voice_ids.intersection_update(ready_ids)
        if not voice_ids:
            continue
        thumbnail = next(
            (
                item.thumbnail_path
                for item in project.speakers
                if item.speaker_id in voice_ids and item.thumbnail_path is not None
            ),
            None,
        )
        projects.append(
            RecentProject(
                manifest_path=manifest,
                title=_project_title(project.root.name),
                duration_seconds=project.duration_seconds,
                voice_count=len(voice_ids),
                thumbnail_path=thumbnail,
                modified_ns=modified_ns,
            )
        )
    return tuple(projects)


def _safe_unique_manifests(root: Path, paths: Sequence[Path]) -> tuple[Path, ...]:
    result = []
    for path in paths:
        resolved = path.expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if (
            resolved.name != "manifest.json"
            or not resolved.parent.name.endswith("-prepared")
            or resolved.parent.name.startswith(".")
            or not resolved.is_file()
            or resolved in result
        ):
            continue
        result.append(resolved)
    return tuple(result)


def _project_title(folder_name: str) -> str:
    stem = _PROJECT_SUFFIX.sub("", folder_name)
    words = re.sub(r"[-_]+", " ", stem).strip()
    return words.title() or "Prepared Video"
