from __future__ import annotations

import json
import math
import selectors
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from typing import Callable

from .transcript import AsrResult, TranscriptError, parse_asr_output

FLUID_AUDIO_REVISION = "5fc19fcde8aff5970ab18c974b109891479384c2"
PARAKEET_MODEL = "parakeet-tdt-0.6b-v3-coreml"
PARAKEET_MODEL_DIRECTORY = (
    Path.home()
    / "Library/Application Support/FluidAudio/Models/parakeet-tdt-0.6b-v3"
)


class TranscriptionError(RuntimeError):
    pass


ProgressCallback = Callable[[float, str], None]


def model_files_fingerprint(directory: Path = PARAKEET_MODEL_DIRECTORY) -> str:
    directory = directory.expanduser().resolve()
    records = []
    if directory.is_dir():
        for path in sorted(item for item in directory.rglob("*") if item.is_file()):
            stat = path.stat()
            records.append(
                f"{path.relative_to(directory)}\t{stat.st_size}\t{stat.st_mtime_ns}\n"
            )
    return sha256("".join(records).encode("utf-8")).hexdigest()


def transcriber_helper_candidates(executable: Path, project_root: Path) -> tuple[Path, ...]:
    executable = executable.expanduser().resolve()
    bundled = executable.parent.parent / "Resources/bin/selective-hearing-transcriber"
    development = (
        project_root.expanduser().resolve()
        / "native/diarizer/.build/release/selective-hearing-transcriber"
    )
    return bundled, development


class FluidAudioTranscriber:
    def __init__(
        self,
        helper_path: Path,
        *,
        timeout_seconds: float = 2 * 60 * 60,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.helper_path = helper_path.expanduser().resolve()
        self.timeout_seconds = timeout_seconds
        self._progress = progress

    def _run_helper(self, command: list[str]) -> None:
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as error:
            raise TranscriptionError(
                f"Local transcription helper could not be started: {error}"
            ) from error
        assert process.stdout is not None
        assert process.stderr is not None
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + self.timeout_seconds
        reported_progress = 0.0

        def report(line: str) -> None:
            nonlocal reported_progress
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                return
            if (
                self._progress is None
                or not isinstance(event, dict)
                or event.get("type") != "progress"
            ):
                return
            value = event.get("value")
            message = event.get("message")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and isinstance(message, str)
                and message.strip()
            ):
                reported_progress = max(
                    reported_progress,
                    min(max(float(value), 0.0), 1.0),
                )
                self._progress(
                    reported_progress,
                    message.strip(),
                )

        try:
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise TranscriptionError(
                        f"Local transcription timed out after {self.timeout_seconds:g} seconds"
                    )
                for key, _ in selector.select(timeout=min(0.25, remaining)):
                    line = key.fileobj.readline()
                    if not line:
                        continue
                    report(line)
            for line in process.stdout:
                report(line)
            stderr = process.stderr.read().strip()
            if process.returncode != 0:
                raise TranscriptionError(
                    f"Local transcription failed: {stderr or 'helper failed'}"
                )
        finally:
            selector.close()
            if process.poll() is None:
                process.kill()
                process.wait()

    def transcribe(self, audio_path: Path, duration_seconds: float) -> AsrResult:
        audio_path = audio_path.expanduser().resolve()
        if not self.helper_path.is_file():
            raise TranscriptionError(
                "Local transcription helper is missing. Run scripts/bootstrap.sh first."
            )
        if not audio_path.is_file():
            raise TranscriptionError(f"Transcription audio does not exist: {audio_path}")
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("audio duration must be finite and positive")

        with tempfile.TemporaryDirectory(prefix="selective-hearing-transcription-") as temp:
            output_path = Path(temp) / "transcription.json"
            command = [str(self.helper_path), str(audio_path), str(output_path)]
            self._run_helper(command)
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
                return parse_asr_output(
                    payload,
                    expected_duration_seconds=duration_seconds,
                )
            except (OSError, json.JSONDecodeError, TranscriptError) as error:
                raise TranscriptionError(
                    f"Local transcription produced invalid output: {error}"
                ) from error
