import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.chunked_extraction import (
    ExtractionCancelled,
    chunk_layout,
    extract_long,
)
from selective_hearing.journal import StageJournal


def test_chunk_layout_handles_zero_short_exact_and_multiple_chunks() -> None:
    chunk = 24 * 16_000
    overlap = 2 * 16_000

    assert chunk_layout(0) == ()
    assert [(item.start_sample, item.end_sample) for item in chunk_layout(10)] == [(0, 10)]
    assert [(item.start_sample, item.end_sample) for item in chunk_layout(chunk)] == [
        (0, chunk)
    ]
    assert [(item.start_sample, item.end_sample) for item in chunk_layout(chunk + 1)] == [
        (0, chunk),
        (chunk - overlap, chunk + 1),
    ]


def test_extract_long_reconstructs_identity_engine_with_exact_sample_count(
    tmp_path: Path,
) -> None:
    sample_count = 50 * 16_000 + 37
    mixture = np.linspace(-0.25, 0.25, sample_count, dtype=np.float32)
    source = tmp_path / "mixture.wav"
    output = tmp_path / "target.wav"
    sf.write(source, mixture, 16_000, subtype="FLOAT")

    extract_long(
        _IdentityEngine(),
        source,
        np.ones(32_000, dtype=np.float32),
        output,
        StageJournal(tmp_path / "journal.json"),
        stage_prefix="extract/person-1",
        model_hash="model-v1",
    )
    restored, sample_rate = sf.read(output, dtype="float32")

    assert sample_rate == 16_000
    assert len(restored) == sample_count
    assert np.max(np.abs(restored - mixture)) < 1e-6


def test_extract_long_resumes_without_rerunning_completed_chunk(tmp_path: Path) -> None:
    sample_count = 50 * 16_000
    source = tmp_path / "mixture.wav"
    output = tmp_path / "target.wav"
    sf.write(source, np.ones(sample_count, dtype=np.float32) * 0.1, 16_000)
    engine = _CountingIdentityEngine()
    journal = StageJournal(tmp_path / "journal.json")

    with pytest.raises(ExtractionCancelled):
        extract_long(
            engine,
            source,
            np.ones(32_000, dtype=np.float32),
            output,
            journal,
            stage_prefix="extract/person-1",
            model_hash="model-v1",
            cancellation=_CancelAfterEngineCalls(engine, 1),
        )
    assert engine.calls == 1

    extract_long(
        engine,
        source,
        np.ones(32_000, dtype=np.float32),
        output,
        StageJournal(tmp_path / "journal.json"),
        stage_prefix="extract/person-1",
        model_hash="model-v1",
    )

    assert engine.calls == len(chunk_layout(sample_count))


def test_extract_long_invalidates_chunks_when_engine_implementation_changes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "mixture.wav"
    output = tmp_path / "target.wav"
    mixture = np.ones(16_000, dtype=np.float32) * 0.1
    sf.write(source, mixture, 16_000, subtype="FLOAT")
    journal_path = tmp_path / "journal.json"
    extract_long(
        _IdentityEngine(),
        source,
        np.ones(32_000, dtype=np.float32),
        output,
        StageJournal(journal_path),
        stage_prefix="extract/person-1",
        model_hash="same-model-label",
    )
    changed = _DoubleEngine()

    extract_long(
        changed,
        source,
        np.ones(32_000, dtype=np.float32),
        output,
        StageJournal(journal_path),
        stage_prefix="extract/person-1",
        model_hash="same-model-label",
    )
    restored, _ = sf.read(output, dtype="float32")

    assert changed.calls == 1
    assert np.max(np.abs(restored - mixture * 2)) < 1e-6


@pytest.mark.long_media
@pytest.mark.skipif(
    os.environ.get("RUN_LONG_MEDIA_TESTS") != "1",
    reason="set RUN_LONG_MEDIA_TESTS=1 to run the 30-minute media gate",
)
def test_extract_long_resumes_30_minute_fixture_with_bounded_chunk_reads(
    tmp_path: Path,
) -> None:
    total_samples = 30 * 60 * 16_000
    source = tmp_path / "thirty-minutes.wav"
    output = tmp_path / "target.wav"
    block = np.linspace(-0.1, 0.1, 16_000, dtype=np.float32)
    with sf.SoundFile(
        source,
        mode="w",
        samplerate=16_000,
        channels=1,
        subtype="FLOAT",
    ) as writer:
        for _ in range(30 * 60):
            writer.write(block)
    engine = _CountingIdentityEngine()
    journal_path = tmp_path / "journal.json"

    with pytest.raises(ExtractionCancelled):
        extract_long(
            engine,
            source,
            np.ones(32_000, dtype=np.float32),
            output,
            StageJournal(journal_path),
            stage_prefix="extract/person-1",
            model_hash="model-v1",
            cancellation=_CancelAfterEngineCalls(engine, 3),
        )
    completed_before_resume = engine.calls
    assert completed_before_resume == 3

    extract_long(
        engine,
        source,
        np.ones(32_000, dtype=np.float32),
        output,
        StageJournal(journal_path),
        stage_prefix="extract/person-1",
        model_hash="model-v1",
    )
    with sf.SoundFile(output) as restored:
        assert restored.samplerate == 16_000
        assert len(restored) == total_samples
    assert engine.calls == len(chunk_layout(total_samples))
    assert max(engine.sample_counts) <= 24 * 16_000


class _IdentityEngine:
    def extract_chunk(self, mixture, enrollment):
        return np.asarray(mixture, dtype=np.float32).copy()


class _CountingIdentityEngine(_IdentityEngine):
    def __init__(self):
        self.calls = 0
        self.sample_counts = []

    def extract_chunk(self, mixture, enrollment):
        self.calls += 1
        self.sample_counts.append(len(mixture))
        return super().extract_chunk(mixture, enrollment)


class _DoubleEngine(_IdentityEngine):
    def __init__(self):
        self.calls = 0

    def extract_chunk(self, mixture, enrollment):
        self.calls += 1
        return np.asarray(mixture, dtype=np.float32) * 2


class _CancelAfterEngineCalls:
    def __init__(self, engine, calls):
        self.engine = engine
        self.calls = calls

    def is_cancelled(self):
        return self.engine.calls >= self.calls
