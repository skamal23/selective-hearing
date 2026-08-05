from __future__ import annotations

import argparse
import contextlib
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Sequence

from .domain import PreparedProject, VideoInfo
from .media import probe_video
from .project import load_project, validate_project_media_quick
from .recent_projects import discover_recent_projects
from .transcript_export import render_transcript
from .transcript_service import (
    generate_project_transcript,
    load_project_transcript,
    transcript_document_payload,
    transcript_status_payload,
)
from .transcription import FluidAudioTranscriber
from .video_export import build_speaking_filter, mp4_export_arguments, prepare_speaking_ranges

DEFAULT_OUTPUT_ROOT = Path.home() / "Movies" / "Selective Hearing"


def project_payload(
    project: PreparedProject,
    *,
    manifest_path: Path,
    video: VideoInfo | None = None,
) -> Dict[str, Any]:
    video = video or probe_video(project.source_video)
    tracks_by_speaker = {
        track.speaker_id: track
        for track in project.audio_tracks
        if track.speaker_id is not None
    }
    original = next(
        (track for track in project.audio_tracks if track.speaker_id is None),
        None,
    )
    ready = [
        speaker
        for speaker in project.speakers
        if speaker.voice_status in {"ready", "legacy"}
        and speaker.speaker_id in tracks_by_speaker
    ]

    tracks = []
    if original is not None:
        tracks.append(
            {
                "trackId": original.track_id,
                "label": "Original",
                "speakerId": None,
                "path": str(original.path.expanduser().resolve()),
            }
        )
    speakers = []
    for index, speaker in enumerate(ready, start=1):
        track = tracks_by_speaker[speaker.speaker_id]
        label = f"Person {index}"
        tracks.append(
            {
                "trackId": track.track_id,
                "label": label,
                "speakerId": speaker.speaker_id,
                "path": str(track.path.expanduser().resolve()),
            }
        )
        speakers.append(
            {
                "speakerId": speaker.speaker_id,
                "label": label,
                "trackId": track.track_id,
                "thumbnailPath": (
                    None
                    if speaker.thumbnail_path is None
                    else str(speaker.thumbnail_path.expanduser().resolve())
                ),
                "activity": [
                    [item.start_seconds, item.end_seconds]
                    for item in speaker.activity
                ],
                "observations": [
                    [
                        round(item.time_seconds, 3),
                        round(item.box.x, 4),
                        round(item.box.y, 4),
                        round(item.box.width, 4),
                        round(item.box.height, 4),
                    ]
                    for item in speaker.observations
                ],
            }
        )

    return {
        "manifestPath": str(manifest_path.expanduser().resolve()),
        "rootPath": str(project.root.expanduser().resolve()),
        "sourceVideoPath": str(project.source_video.expanduser().resolve()),
        "video": {
            "width": video.width,
            "height": video.height,
            "frameRate": video.frame_rate,
            "durationSeconds": project.duration_seconds,
        },
        "tracks": tracks,
        "speakers": speakers,
        "transcript": transcript_status_payload(project),
    }


def recent_projects_payload(output_root: Path) -> list[Dict[str, Any]]:
    entries = discover_recent_projects(output_root, (), limit=12)
    return [
        {
            "manifestPath": str(item.manifest_path),
            "title": item.title,
            "durationSeconds": item.duration_seconds,
            "voiceCount": item.voice_count,
            "thumbnailPath": (
                None if item.thumbnail_path is None else str(item.thumbnail_path)
            ),
            "modifiedNs": item.modified_ns,
        }
        for item in entries
    ]


def _emit(payload: Dict[str, Any], *, stream=None) -> None:
    print(
        json.dumps(payload, separators=(",", ":")),
        file=stream or sys.stdout,
        flush=True,
    )


def _load_payload(manifest: Path) -> Dict[str, Any]:
    project = load_project(manifest)
    video = validate_project_media_quick(project)
    return project_payload(project, manifest_path=manifest, video=video)


def _prepare(video_path: Path, output_root: Path) -> None:
    # Keep the ML stack out of lightweight probe, project, and recent commands.
    from .pipeline import CancellationToken, prepare_video

    cancellation = CancellationToken()
    event_stream = sys.stdout

    def cancel(_signum, _frame) -> None:
        cancellation.cancel()

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)

    with contextlib.redirect_stdout(sys.stderr):
        project = prepare_video(
            video_path,
            output_root,
            progress=lambda value, message: _emit(
                {"type": "progress", "value": value, "message": message},
                stream=event_stream,
            ),
            cancellation=cancellation,
        )
    _emit(
        {
            "type": "complete",
            "project": project_payload(
                project,
                manifest_path=project.root / "manifest.json",
            ),
        }
    )


def _track_for_id(project: PreparedProject, track_id: str):
    track = next(
        (candidate for candidate in project.audio_tracks if candidate.track_id == track_id),
        None,
    )
    if track is None:
        raise ValueError(f"Unknown audio track: {track_id}")
    return track


def _export_audio(manifest: Path, track_id: str, destination: Path) -> None:
    project = load_project(manifest)
    track = _track_for_id(project, track_id)
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = (
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(track.path),
        "-map_metadata",
        "-1",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "2",
        str(destination),
    )
    subprocess.run(command, check=True)
    _emit({"type": "complete", "path": str(destination)})


def _export_video(manifest: Path, track_id: str, destination: Path) -> None:
    project = load_project(manifest)
    track = _track_for_id(project, track_id)
    if track.speaker_id is None:
        raise ValueError("Speaking clips require a separated voice track")
    speaker = next(
        (item for item in project.speakers if item.speaker_id == track.speaker_id),
        None,
    )
    if speaker is None:
        raise ValueError(f"Unknown speaker: {track.speaker_id}")
    ranges = prepare_speaking_ranges(
        speaker.activity,
        duration_seconds=project.duration_seconds,
    )
    if not ranges:
        raise ValueError("No speaking clips are available for this person")
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="selective-hearing-",
        suffix=".ffscript",
        delete=False,
    ) as handle:
        handle.write(build_speaking_filter(ranges))
        script = Path(handle.name)
    try:
        subprocess.run(
            (
                "ffmpeg",
                *mp4_export_arguments(
                    project.source_video,
                    track.path,
                    script,
                    destination,
                ),
            ),
            check=True,
        )
    finally:
        script.unlink(missing_ok=True)
    _emit({"type": "complete", "path": str(destination)})


def _transcribe_project(
    manifest: Path,
    helper: Path,
    *,
    progress: Callable[[float, str], None],
) -> dict:
    project = load_project(manifest)
    validate_project_media_quick(project)
    progress(0.02, "Preparing the private transcription model")

    def native_progress(value: float, message: str) -> None:
        progress(
            min(0.94, 0.02 + value * 0.92),
            "Finalizing local transcription" if value >= 1.0 else message,
        )

    document = generate_project_transcript(
        project,
        FluidAudioTranscriber(helper, progress=native_progress),
    )
    progress(0.96, "Linking words to speakers")
    payload = transcript_document_payload(document)
    progress(1.0, "Transcript ready")
    return payload


def _transcript_status(manifest: Path) -> dict:
    project = load_project(manifest)
    validate_project_media_quick(project)
    return transcript_status_payload(project)


def _speaker_labels(project: PreparedProject) -> dict[str, str]:
    ready = [
        speaker
        for speaker in project.speakers
        if speaker.voice_status in {"ready", "legacy"}
    ]
    return {
        speaker.speaker_id: f"Person {index}"
        for index, speaker in enumerate(ready, start=1)
    }


def _export_transcript(
    manifest: Path,
    format_name: str,
    destination: Path,
    speaker_id: str | None,
) -> None:
    project = load_project(manifest)
    validate_project_media_quick(project)
    document = load_project_transcript(project)
    if document is None:
        raise ValueError("Transcript is not ready yet")
    rendered = render_transcript(
        document,
        format_name,
        labels=_speaker_labels(project),
        speaker_id=speaker_id,
    )
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{destination.name}.",
        dir=destination.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(rendered)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    _emit({"type": "complete", "path": str(destination)})


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="selective-hearing-bridge")
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe = subparsers.add_parser("probe")
    probe.add_argument("video", type=Path)

    project = subparsers.add_parser("project")
    project.add_argument("manifest", type=Path)

    recent = subparsers.add_parser("recent")
    recent.add_argument("output_root", type=Path, nargs="?", default=DEFAULT_OUTPUT_ROOT)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("video", type=Path)
    prepare.add_argument("output_root", type=Path, nargs="?", default=DEFAULT_OUTPUT_ROOT)

    export_audio = subparsers.add_parser("export-audio")
    export_audio.add_argument("manifest", type=Path)
    export_audio.add_argument("track_id")
    export_audio.add_argument("destination", type=Path)

    export_video = subparsers.add_parser("export-video")
    export_video.add_argument("manifest", type=Path)
    export_video.add_argument("track_id")
    export_video.add_argument("destination", type=Path)

    transcript_status = subparsers.add_parser("transcript-status")
    transcript_status.add_argument("manifest", type=Path)

    transcribe = subparsers.add_parser("transcribe")
    transcribe.add_argument("manifest", type=Path)
    transcribe.add_argument("helper", type=Path)

    export_transcript = subparsers.add_parser("export-transcript")
    export_transcript.add_argument("manifest", type=Path)
    export_transcript.add_argument("format", choices=("txt", "vtt", "json"))
    export_transcript.add_argument("destination", type=Path)
    export_transcript.add_argument("--speaker-id")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "probe":
            info = probe_video(args.video)
            _emit(
                {
                    "type": "complete",
                    "video": {
                        "path": str(info.path),
                        "width": info.width,
                        "height": info.height,
                        "frameRate": info.frame_rate,
                        "durationSeconds": info.duration_seconds,
                    },
                }
            )
        elif args.command == "project":
            _emit({"type": "complete", "project": _load_payload(args.manifest)})
        elif args.command == "recent":
            _emit(
                {
                    "type": "complete",
                    "projects": recent_projects_payload(args.output_root),
                }
            )
        elif args.command == "prepare":
            _prepare(args.video, args.output_root)
        elif args.command == "export-audio":
            _export_audio(args.manifest, args.track_id, args.destination)
        elif args.command == "export-video":
            _export_video(args.manifest, args.track_id, args.destination)
        elif args.command == "transcript-status":
            _emit({"type": "complete", "transcript": _transcript_status(args.manifest)})
        elif args.command == "transcribe":
            document = _transcribe_project(
                args.manifest,
                args.helper,
                progress=lambda value, message: _emit(
                    {
                        "type": "progress",
                        "value": value,
                        "message": message,
                        "manifestPath": str(args.manifest.expanduser().resolve()),
                    }
                ),
            )
            _emit(
                {
                    "type": "complete",
                    "manifestPath": str(args.manifest.expanduser().resolve()),
                    "document": document,
                }
            )
        elif args.command == "export-transcript":
            _export_transcript(
                args.manifest,
                args.format,
                args.destination,
                args.speaker_id,
            )
    except Exception as error:
        _emit({"type": "error", "message": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
