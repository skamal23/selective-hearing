from __future__ import annotations

import hashlib
import inspect
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence, Tuple

import numpy as np
import soundfile as sf

from .assets import sha256_file
from .extraction import validate_audio
from .journal import StageJournal


class ChunkExtractionError(RuntimeError):
    pass


class ExtractionCancelled(RuntimeError):
    pass


class ChunkEngine(Protocol):
    def extract_chunk(
        self,
        mixture: Sequence[float],
        enrollment: Sequence[float],
    ) -> np.ndarray:
        ...


class Cancellation(Protocol):
    def is_cancelled(self) -> bool:
        ...


@dataclass(frozen=True)
class ChunkWindow:
    index: int
    start_sample: int
    end_sample: int

    @property
    def sample_count(self) -> int:
        return self.end_sample - self.start_sample


def _audio_vector(value: Sequence[float], label: str) -> np.ndarray:
    audio = np.asarray(value, dtype=np.float32)
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError(f"{label} must be a non-empty mono vector")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"{label} must contain finite samples")
    return np.ascontiguousarray(audio)


def chunk_layout(
    total_samples: int,
    *,
    chunk_samples: int = 24 * 16_000,
    overlap_samples: int = 2 * 16_000,
) -> Tuple[ChunkWindow, ...]:
    if isinstance(total_samples, bool) or total_samples < 0:
        raise ValueError("total sample count must be non-negative")
    if chunk_samples <= 0 or overlap_samples < 0 or overlap_samples >= chunk_samples:
        raise ValueError("invalid extraction chunk geometry")
    if total_samples == 0:
        return ()
    step = chunk_samples - overlap_samples
    windows = []
    start = 0
    index = 0
    while start < total_samples:
        end = min(start + chunk_samples, total_samples)
        windows.append(ChunkWindow(index, start, end))
        if end == total_samples:
            break
        start += step
        index += 1
    return tuple(windows)


def extract_long(
    engine: ChunkEngine,
    mixture_path: Path,
    enrollment: Sequence[float],
    output_path: Path,
    journal: StageJournal,
    *,
    stage_prefix: str,
    model_hash: str,
    cancellation: Optional[Cancellation] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    source_hash: Optional[str] = None,
) -> Path:
    enrollment_audio = _audio_vector(enrollment, "enrollment")
    mixture_path = mixture_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    with sf.SoundFile(mixture_path) as source:
        if source.samplerate != 16_000 or source.channels != 1:
            raise ValueError("long extraction mixture must be 16 kHz mono")
        total_samples = len(source)
    windows = chunk_layout(total_samples)
    if not windows:
        raise ValueError("long extraction mixture must not be empty")
    if not model_hash:
        raise ValueError("model hash is required for resumable extraction")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = output_path.parent / f".{output_path.stem}-chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    if source_hash is None:
        source_hash = sha256_file(mixture_path)
    elif not isinstance(source_hash, str) or len(source_hash) != 64:
        raise ValueError("source hash must be a SHA-256 digest")
    enrollment_hash = hashlib.sha256(enrollment_audio.tobytes()).hexdigest()
    parameters_hash = hashlib.sha256(
        json.dumps(
            {
                "chunk_samples": 24 * 16_000,
                "engine_implementation": _implementation_hash(engine),
                "overlap_samples": 2 * 16_000,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    chunk_paths = []
    with sf.SoundFile(mixture_path) as source:
        for window in windows:
            if cancellation is not None and cancellation.is_cancelled():
                raise ExtractionCancelled("Target extraction was cancelled")
            key = f"{stage_prefix}/chunk-{window.index:04d}"
            chunk_path = chunk_dir / f"chunk-{window.index:04d}.wav"
            inputs = {
                "source": source_hash,
                "enrollment": enrollment_hash,
                "model": model_hash,
                "parameters": parameters_hash,
                "range": f"{window.start_sample}:{window.end_sample}",
            }
            record = journal.get(key)
            reusable = (
                journal.is_reusable(key, inputs=inputs)
                and chunk_path.is_file()
                and record is not None
                and dict(record.outputs).get("wav") == sha256_file(chunk_path)
            )
            if not reusable:
                journal.begin(key, inputs=inputs)
                try:
                    source.seek(window.start_sample)
                    mixture = source.read(window.sample_count, dtype="float32", always_2d=False)
                    if len(mixture) != window.sample_count:
                        raise ChunkExtractionError("could not read complete mixture chunk")
                    result = np.asarray(
                        engine.extract_chunk(mixture, enrollment_audio),
                        dtype=np.float32,
                    )
                    if result.shape != (window.sample_count,) or not np.all(np.isfinite(result)):
                        raise ChunkExtractionError("chunk engine produced invalid audio")
                    _atomic_chunk_wav(chunk_path, result)
                    journal.complete(key, outputs={"wav": sha256_file(chunk_path)})
                except Exception as error:
                    journal.fail(key, str(error) or error.__class__.__name__)
                    raise
            chunk_paths.append(chunk_path)
            if progress:
                progress(
                    (window.index + 1) / len(windows),
                    f"Extracted target chunk {window.index + 1} of {len(windows)}",
                )

    _stitch_chunks(chunk_paths, windows, total_samples, output_path)
    validate_audio(
        output_path,
        sample_rate=16_000,
        channels=1,
        expected_sample_count=total_samples,
    )
    return output_path


def _implementation_hash(engine: object) -> str:
    implementation = engine if inspect.isfunction(engine) else type(engine)
    identity = f"{implementation.__module__}.{implementation.__qualname__}"
    try:
        source = inspect.getsource(implementation)
    except (OSError, TypeError):
        method = getattr(engine, "extract_chunk", None)
        code = getattr(method, "__code__", None)
        source = code.co_code.hex() if code is not None else identity
    return hashlib.sha256(f"{identity}\n{source}".encode("utf-8")).hexdigest()


def _atomic_chunk_wav(path: Path, audio: np.ndarray) -> None:
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}.", suffix=".wav", dir=path.parent, delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        sf.write(temporary_path, audio, 16_000, subtype="FLOAT")
        validate_audio(
            temporary_path,
            sample_rate=16_000,
            channels=1,
            expected_sample_count=len(audio),
        )
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _stitch_chunks(
    chunk_paths: Sequence[Path],
    windows: Sequence[ChunkWindow],
    total_samples: int,
    output_path: Path,
) -> None:
    with tempfile.NamedTemporaryFile(
        prefix=f".{output_path.stem}.",
        suffix=".wav",
        dir=output_path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        pending, _ = sf.read(chunk_paths[0], dtype="float32", always_2d=False)
        pending_end = windows[0].end_sample
        with sf.SoundFile(
            temporary_path,
            mode="w",
            samplerate=16_000,
            channels=1,
            subtype="FLOAT",
        ) as output:
            for path, window in zip(chunk_paths[1:], windows[1:]):
                current, _ = sf.read(path, dtype="float32", always_2d=False)
                overlap = pending_end - window.start_sample
                if overlap < 0 or overlap > len(pending) or overlap > len(current):
                    raise ChunkExtractionError("invalid extraction overlap geometry")
                if overlap:
                    output.write(pending[:-overlap])
                    phase = np.linspace(0.0, np.pi / 2, overlap, dtype=np.float32)
                    fade_out = np.cos(phase) ** 2
                    fade_in = np.sin(phase) ** 2
                    output.write(pending[-overlap:] * fade_out + current[:overlap] * fade_in)
                    pending = current[overlap:]
                else:
                    output.write(pending)
                    pending = current
                pending_end = window.end_sample
            output.write(pending)
        with sf.SoundFile(temporary_path) as result:
            if len(result) != total_samples:
                raise ChunkExtractionError(
                    f"stitched target has {len(result)} samples; expected {total_samples}"
                )
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
