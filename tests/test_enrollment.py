from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selective_hearing.domain import FaceBox, FaceObservation, FaceTracklet, SpeakerTrack, TimeRange
from selective_hearing.enrollment import (
    EnrollmentBuilder,
    EnrollmentCandidateError,
    EnrollmentUnavailableError,
    VoiceEvidence,
    _SpeechCandidate,
    observed_active_ranges,
)


def test_observed_active_ranges_split_at_missing_face_and_inactive_frame(tmp_path: Path) -> None:
    tracklet = _tracklet(tmp_path, "tracklet-1", (0, 1, 3, 4, 5))
    scores = (1.0, 1.0, 1.0, -0.1, 1.0, 1.0)

    ranges = observed_active_ranges(tracklet, scores)

    assert [(item.start_seconds, item.end_seconds) for item in ranges] == pytest.approx(
        [(0.0, 0.08), (0.16, 0.24)]
    )


def test_competing_active_face_is_excluded_from_enrollment(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(75)))
    competitor = _tracklet(tmp_path, "competitor", tuple(range(25, 50)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(48_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())

    enrollment = builder.build(
        person,
        (target, competitor),
        {"target": (1.0,) * 75, "competitor": (1.0,) * 25},
        audio,
        tmp_path / "enrollment.wav",
    )

    assert enrollment.duration_seconds == pytest.approx(2.0)
    assert [(item.start_seconds, item.end_seconds) for item in enrollment.source_ranges] == [
        (0.0, 1.0),
        (2.0, 3.0),
    ]


def test_stronger_target_score_survives_weaker_simultaneous_face(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(75)))
    competitor = _tracklet(tmp_path, "competitor", tuple(range(75)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(48_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())

    enrollment = builder.build(
        person,
        (target, competitor),
        {"target": (2.0,) * 75, "competitor": (1.0,) * 75},
        audio,
        tmp_path / "enrollment.wav",
    )

    assert enrollment.duration_seconds == pytest.approx(3.0)
    assert enrollment.source_ranges == (TimeRange(0.0, 3.0),)


def test_enrollment_rejects_less_than_two_seconds_of_valid_speech(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(25)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(16_000, dtype=np.float32) * 0.1, 16_000)
    extractor = _CountingExtractor()
    builder = EnrollmentBuilder(extractor, _AllSpeechVAD(), _ConstantEmbedder())

    with pytest.raises(EnrollmentUnavailableError, match="two seconds"):
        builder.build(
            person,
            (target,),
            {"target": (1.0,) * 25},
            audio,
            tmp_path / "enrollment.wav",
        )
    assert extractor.calls == 0


def test_enrollment_caps_output_at_ten_seconds(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(300)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(192_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())

    enrollment = builder.build(
        person,
        (target,),
        {"target": (1.0,) * 300},
        audio,
        tmp_path / "enrollment.wav",
    )
    samples, sample_rate = sf.read(enrollment.path, dtype="float32")

    assert enrollment.duration_seconds == 10.0
    assert sample_rate == 16_000
    assert len(samples) == 160_000
    assert enrollment.metadata_path.is_file()


def test_enrollment_keeps_highest_confidence_spans_before_chronological_order(
    tmp_path: Path,
) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(300)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(192_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())

    enrollment = builder.build(
        person,
        (target,),
        {"target": (0.1,) * 150 + (2.0,) * 150},
        audio,
        tmp_path / "enrollment.wav",
    )

    assert enrollment.source_ranges == (TimeRange(6.0, 12.0), TimeRange(0.0, 4.0))


def test_enrollment_consistency_rejects_candidate_below_identity_median() -> None:
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())
    second = np.array([0.9, np.sqrt(0.19), 0.0], dtype=np.float32)
    third_y = (0.6 - 0.9 * 0.6) / np.sqrt(0.19)
    third = np.array(
        [0.6, third_y, np.sqrt(1 - 0.6**2 - third_y**2)],
        dtype=np.float32,
    )
    candidates = tuple(
        _SpeechCandidate(
            np.ones(4_000, dtype=np.float32),
            TimeRange(index, index + 0.25),
            embedding,
        )
        for index, embedding in enumerate(
            (np.array([1.0, 0.0, 0.0], dtype=np.float32), second, third)
        )
    )

    accepted, _ = builder._consistent_candidates(candidates, ())

    assert len(accepted) == 2
    assert [item.source_range for item in accepted] == [
        TimeRange(0, 0.25),
        TimeRange(1, 1.25),
    ]


def test_enrollment_accepts_a_strong_pair_among_unrelated_noisy_candidates() -> None:
    builder = EnrollmentBuilder(_CopyExtractor(), _AllSpeechVAD(), _ConstantEmbedder())
    candidates = tuple(
        _SpeechCandidate(
            np.ones(16_000, dtype=np.float32),
            TimeRange(index, index + 1),
            embedding,
        )
        for index, embedding in enumerate(
            (
                np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.48, 0.0, 0.0, np.sqrt(1 - 0.48**2), 0.0], dtype=np.float32),
                np.array([0.70, 0.0, 0.0, 0.0, np.sqrt(1 - 0.70**2)], dtype=np.float32),
            )
        )
    )

    accepted, _ = builder._consistent_candidates(candidates, ())

    assert [item.source_range for item in accepted] == [
        TimeRange(0, 1),
        TimeRange(4, 5),
    ]


def test_enrollment_collection_is_bounded_and_time_diverse_on_long_fragmented_video(
    tmp_path: Path,
) -> None:
    frame_count = 5 * 60 * 25
    target = _tracklet(tmp_path, "target", tuple(range(frame_count)))
    person = _person(tmp_path, "target")
    extractor = _SyntheticExtractor()
    builder = EnrollmentBuilder(extractor, _AllSpeechVAD(), _ConstantEmbedder())
    scores = tuple(1.0 if frame % 8 < 7 else -1.0 for frame in range(frame_count))

    evidence = builder.collect(
        person,
        (target,),
        {"target": scores},
        tmp_path / "unused.wav",
    )

    assert extractor.calls <= 64
    assert len(evidence.candidates) <= 128
    assert sum(len(item.audio) for item in evidence.candidates) <= 60 * 16_000
    starts = [item.source_range.start_seconds for item in evidence.candidates]
    assert min(starts) < 30
    assert max(starts) > 270


def test_enrollment_skips_unusable_candidate_span_and_keeps_valid_evidence(
    tmp_path: Path,
) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(300)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(192_000, dtype=np.float32) * 0.1, 16_000)
    extractor = _RejectFirstCandidateExtractor()
    builder = EnrollmentBuilder(extractor, _AllSpeechVAD(), _ConstantEmbedder())

    evidence = builder.collect(
        person,
        (target,),
        {"target": (1.0,) * 300},
        audio,
    )

    assert extractor.calls == 2
    assert sum(len(item.audio) for item in evidence.candidates) == 6 * 16_000


def test_enrollment_reports_unavailable_when_every_candidate_span_is_unusable(
    tmp_path: Path,
) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(300)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(192_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(
        _RejectEveryCandidateExtractor(),
        _AllSpeechVAD(),
        _ConstantEmbedder(),
    )

    with pytest.raises(EnrollmentUnavailableError, match="No speech remained"):
        builder.collect(
            person,
            (target,),
            {"target": (1.0,) * 300},
            audio,
        )


def test_enrollment_does_not_hide_unexpected_extractor_failure(tmp_path: Path) -> None:
    target = _tracklet(tmp_path, "target", tuple(range(300)))
    person = _person(tmp_path, "target")
    audio = tmp_path / "processing.wav"
    sf.write(audio, np.ones(192_000, dtype=np.float32) * 0.1, 16_000)
    builder = EnrollmentBuilder(
        _BrokenExtractor(),
        _AllSpeechVAD(),
        _ConstantEmbedder(),
    )

    with pytest.raises(RuntimeError, match="decoder broke"):
        builder.collect(
            person,
            (target,),
            {"target": (1.0,) * 300},
            audio,
        )


def test_final_enrollment_embedding_is_computed_from_written_audio(
    tmp_path: Path,
) -> None:
    embedder = _FinalAudioEmbedder((0.8, 0.6))
    builder = EnrollmentBuilder(
        _CopyExtractor(),
        _AllSpeechVAD(),
        embedder,
        minimum_seconds=2.0,
    )
    evidence = VoiceEvidence(
        "person-1",
        (
            _SpeechCandidate(
                np.ones(16_000, dtype=np.float32) * 0.1,
                TimeRange(0.0, 1.0),
                np.array([1.0, 0.0], dtype=np.float32),
            ),
            _SpeechCandidate(
                np.ones(16_000, dtype=np.float32) * 0.2,
                TimeRange(2.0, 3.0),
                np.array([1.0, 0.0], dtype=np.float32),
            ),
        ),
    )

    enrollment = builder.finalize(evidence, tmp_path / "enrollment.wav")
    persisted, sample_rate = sf.read(enrollment.path, dtype="float32")

    assert enrollment.embedding == pytest.approx((0.8, 0.6))
    assert embedder.sample_counts == [32_000]
    assert sample_rate == 16_000
    assert sf.info(enrollment.path).subtype == "FLOAT"
    assert np.array_equal(embedder.inputs[0], persisted)


def test_final_enrollment_rejects_combined_audio_that_changes_identity(
    tmp_path: Path,
) -> None:
    builder = EnrollmentBuilder(
        _CopyExtractor(),
        _AllSpeechVAD(),
        _FinalAudioEmbedder((0.0, 1.0)),
        minimum_seconds=2.0,
    )
    evidence = VoiceEvidence(
        "person-1",
        (
            _SpeechCandidate(
                np.ones(32_000, dtype=np.float32) * 0.1,
                TimeRange(0.0, 2.0),
                np.array([1.0, 0.0], dtype=np.float32),
            ),
        ),
    )

    with pytest.raises(EnrollmentUnavailableError, match="combined voice"):
        builder.finalize(evidence, tmp_path / "enrollment.wav")

    assert not (tmp_path / "enrollment.wav").exists()


class _CopyExtractor:
    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        audio, sample_rate = sf.read(processing_wav, dtype="float32")
        start = round(source_range.start_seconds * sample_rate)
        end = round(source_range.end_seconds * sample_rate)
        sf.write(output_wav, audio[start:end], sample_rate)


class _CountingExtractor(_CopyExtractor):
    def __init__(self):
        self.calls = 0

    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        self.calls += 1
        super().extract_visible_span(processing_wav, tracklet, source_range, output_wav)


class _SyntheticExtractor:
    def __init__(self):
        self.calls = 0

    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        self.calls += 1
        sample_count = round(
            (source_range.end_seconds - source_range.start_seconds) * 16_000
        )
        sf.write(output_wav, np.ones(sample_count, dtype=np.float32) * 0.1, 16_000)


class _RejectFirstCandidateExtractor(_CopyExtractor):
    def __init__(self):
        self.calls = 0

    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        self.calls += 1
        if self.calls == 1:
            raise EnrollmentCandidateError("quiet candidate")
        super().extract_visible_span(processing_wav, tracklet, source_range, output_wav)


class _RejectEveryCandidateExtractor:
    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        raise EnrollmentCandidateError("quiet candidate")


class _BrokenExtractor:
    def extract_visible_span(self, processing_wav, tracklet, source_range, output_wav):
        raise RuntimeError("decoder broke")


class _AllSpeechVAD:
    def speech_ranges(self, audio):
        from selective_hearing.domain import TimeRange

        return (TimeRange(0.0, len(audio) / 16_000),)


class _ConstantEmbedder:
    def speaker_embedding(self, audio):
        return np.array([1.0, 0.0], dtype=np.float32)


class _FinalAudioEmbedder:
    def __init__(self, embedding) -> None:
        self.embedding = np.asarray(embedding, dtype=np.float32)
        self.sample_counts = []
        self.inputs = []

    def speaker_embedding(self, audio):
        self.sample_counts.append(len(audio))
        self.inputs.append(np.asarray(audio, dtype=np.float32).copy())
        return self.embedding


def _tracklet(root: Path, tracklet_id: str, frame_indices) -> FaceTracklet:
    video = root / f"{tracklet_id}.mp4"
    video.touch()
    observations = tuple(
        FaceObservation(index / 25, FaceBox(0.1, 0.1, 0.2, 0.2))
        for index in frame_indices
    )
    return FaceTracklet(
        tracklet_id,
        0,
        observations,
        video,
        representative_embedding=(1.0, 0.0),
        quality_score=0.5,
    )


def _person(root: Path, tracklet_id: str) -> SpeakerTrack:
    return SpeakerTrack(
        "person-1",
        (),
        root / f"{tracklet_id}.mp4",
        tracklet_ids=(tracklet_id,),
        voice_status="unavailable",
    )
