from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.extraction import InvalidStemError, validate_stem


def test_validate_stem_accepts_matching_16khz_audio(tmp_path: Path) -> None:
    stem = tmp_path / "stem.wav"
    sf.write(stem, np.zeros(32_000, dtype=np.float32), 16_000)

    validate_stem(stem, expected_duration_seconds=2.0)


def test_validate_stem_rejects_duration_mismatch(tmp_path: Path) -> None:
    stem = tmp_path / "stem.wav"
    sf.write(stem, np.zeros(16_000, dtype=np.float32), 16_000)

    with pytest.raises(InvalidStemError, match="duration"):
        validate_stem(stem, expected_duration_seconds=2.0)


def test_validate_stem_rejects_silent_output(tmp_path: Path) -> None:
    stem = tmp_path / "stem.wav"
    sf.write(stem, np.zeros(16_000, dtype=np.float32), 16_000)

    with pytest.raises(InvalidStemError, match="silent"):
        validate_stem(stem, expected_duration_seconds=1.0, require_signal=True)
