from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.association import FaceVoiceAssociation
from selective_hearing.diarization import Diarization, DiarizedSegment
from selective_hearing.stems import (
    StemError,
    build_enrollment,
    render_target_stems,
    timeline_regions,
)


def _diarization(*segments: DiarizedSegment, duration: float = 4.0) -> Diarization:
    return Diarization(
        duration,
        tuple(sorted({item.speaker_id for item in segments})),
        segments,
        "FluidAudio",
        "0.12.6",
        0.1,
    )


def _audio(tmp_path: Path, duration: float = 4.0) -> tuple[Path, Path]:
    playback = tmp_path / "playback.wav"
    analysis = tmp_path / "analysis.wav"
    samples48 = np.arange(round(duration * 48_000))
    mono48 = (0.1 * np.sin(2 * np.pi * 220 * samples48 / 48_000)).astype(np.float32)
    sf.write(playback, np.column_stack((mono48, mono48)), 48_000, subtype="FLOAT")
    samples16 = np.arange(round(duration * 16_000))
    mono16 = (0.1 * np.sin(2 * np.pi * 220 * samples16 / 16_000)).astype(np.float32)
    sf.write(analysis, mono16, 16_000, subtype="FLOAT")
    return playback, analysis


def _ready(person: str, voice: str) -> FaceVoiceAssociation:
    return FaceVoiceAssociation(person, voice, "ready", "accepted", 3.0, 1.0, 1.0, 3.0)


def test_timeline_regions_preserve_overlap_sets() -> None:
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 2.5),
        DiarizedSegment("S2", 2.0, 4.0),
    )

    regions = timeline_regions(diarization)

    assert [(item.start_seconds, item.end_seconds, item.speaker_ids) for item in regions] == [
        (0.0, 2.0, ("S1",)),
        (2.0, 2.5, ("S1", "S2")),
        (2.5, 4.0, ("S2",)),
    ]


def test_build_enrollment_uses_only_clean_target_turns(tmp_path: Path) -> None:
    _, analysis = _audio(tmp_path)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 2.5),
        DiarizedSegment("S2", 2.0, 4.0),
    )
    output = tmp_path / "enrollment.wav"

    ranges = build_enrollment(analysis, diarization, "S1", output, minimum_seconds=1.5)
    audio, rate = sf.read(output, dtype="float32")

    assert rate == 16_000
    assert ranges == ((0.0, 2.0),)
    assert len(audio) == 2 * 16_000


def test_build_enrollment_rejects_insufficient_clean_speech(tmp_path: Path) -> None:
    _, analysis = _audio(tmp_path)
    diarization = _diarization(DiarizedSegment("S1", 0.0, 0.8))

    with pytest.raises(StemError, match="clean speech"):
        build_enrollment(analysis, diarization, "S1", tmp_path / "out.wav")


def test_render_stem_is_silent_outside_target_and_copies_clean_turn(
    tmp_path: Path,
) -> None:
    playback, analysis = _audio(tmp_path)
    diarization = _diarization(
        DiarizedSegment("S1", 0.5, 1.5),
        DiarizedSegment("S2", 2.0, 3.0),
    )
    enrollment = tmp_path / "s1.wav"
    sf.write(enrollment, np.ones(32_000, dtype=np.float32) * 0.1, 16_000)

    result = render_target_stems(
        playback,
        analysis,
        diarization,
        (_ready("person-1", "S1"),),
        {"S1": enrollment},
        tmp_path / "stems",
        extractor=None,
    )
    rendered, rate = sf.read(result["person-1"], dtype="float32", always_2d=True)
    original, _ = sf.read(playback, dtype="float32", always_2d=True)

    assert rate == 48_000
    assert len(rendered) == len(original)
    assert np.max(np.abs(rendered[:20_000])) == 0
    assert np.array_equal(rendered[30_000:60_000], original[30_000:60_000])
    assert np.max(np.abs(rendered[96_000:144_000])) == 0


def test_render_calls_extractor_only_for_overlap_and_inserts_target(
    tmp_path: Path,
) -> None:
    playback, analysis = _audio(tmp_path)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 3.0),
        DiarizedSegment("S2", 2.0, 4.0),
    )
    enrollments = {}
    for speaker in ("S1", "S2"):
        path = tmp_path / f"{speaker}.wav"
        sf.write(path, np.ones(32_000, dtype=np.float32) * 0.1, 16_000)
        enrollments[speaker] = path
    extractor = _Extractor()

    result = render_target_stems(
        playback,
        analysis,
        diarization,
        (_ready("person-1", "S1"), _ready("person-2", "S2")),
        enrollments,
        tmp_path / "stems",
        extractor=extractor,
        overlap_context_seconds=0.0,
    )

    assert len(extractor.calls) == 2
    assert all(call[0] == 16_000 for call in extractor.calls)
    first, _ = sf.read(result["person-1"], dtype="float32", always_2d=True)
    assert first[120_000, 0] == pytest.approx(0.25, abs=2e-3)


def test_render_fails_closed_when_overlap_extraction_is_invalid(tmp_path: Path) -> None:
    playback, analysis = _audio(tmp_path)
    diarization = _diarization(
        DiarizedSegment("S1", 0.0, 3.0),
        DiarizedSegment("S2", 2.0, 4.0),
    )
    enrollment = tmp_path / "s1.wav"
    sf.write(enrollment, np.ones(32_000, dtype=np.float32), 16_000)

    result = render_target_stems(
        playback,
        analysis,
        diarization,
        (_ready("person-1", "S1"),),
        {"S1": enrollment},
        tmp_path / "stems",
        extractor=_BrokenExtractor(),
        overlap_context_seconds=0.0,
    )
    rendered, _ = sf.read(result["person-1"], dtype="float32", always_2d=True)

    assert np.max(np.abs(rendered[2 * 48_000 : 3 * 48_000])) == 0


class _Extractor:
    def __init__(self) -> None:
        self.calls = []

    def extract_chunk(self, mixture, enrollment):
        self.calls.append((len(mixture), len(enrollment)))
        return np.ones(len(mixture), dtype=np.float32) * 0.25


class _BrokenExtractor:
    def extract_chunk(self, mixture, enrollment):
        return np.full(len(mixture), np.nan, dtype=np.float32)
