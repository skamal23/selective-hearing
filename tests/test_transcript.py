from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from selective_hearing.domain import TimeRange
from selective_hearing.transcript import (
    TranscriptError,
    attribute_words,
    build_cues,
    create_transcript,
    load_transcript,
    parse_asr_output,
    save_transcript,
)


def _asr_payload() -> dict:
    return {
        "schema_version": 1,
        "engine": "FluidAudio",
        "engine_version": "revision",
        "model": "parakeet-tdt-0.6b-v3-coreml",
        "duration_seconds": 4.0,
        "processing_seconds": 0.2,
        "tokens": [
            {
                "text": "Hello",
                "start_seconds": 0.1,
                "end_seconds": 0.5,
                "confidence": 0.95,
            },
            {
                "text": " there.",
                "start_seconds": 0.5,
                "end_seconds": 0.9,
                "confidence": 0.9,
            },
            {
                "text": "Welcome",
                "start_seconds": 2.0,
                "end_seconds": 2.4,
                "confidence": 0.88,
            },
            {
                "text": " back!",
                "start_seconds": 2.4,
                "end_seconds": 2.8,
                "confidence": 0.92,
            },
        ],
    }


def test_parse_asr_output_preserves_monotonic_timed_tokens() -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)

    assert result.engine == "FluidAudio"
    assert [word.text for word in result.words] == ["Hello", "there.", "Welcome", "back!"]
    assert result.words[-1].end_seconds == 2.8


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda value: value.update(schema_version=2), "schema"),
        (lambda value: value.update(duration_seconds=5.0), "duration"),
        (lambda value: value["tokens"][0].update(text="  "), "text"),
        (lambda value: value["tokens"][0].update(start_seconds=-0.1), "bounds"),
        (lambda value: value["tokens"][0].update(end_seconds=0.0), "before"),
        (lambda value: value["tokens"][0].update(confidence=1.1), "confidence"),
        (lambda value: value["tokens"][1].update(start_seconds=0.05), "ordered"),
    ],
)
def test_parse_asr_output_rejects_invalid_payload(mutate, message: str) -> None:
    payload = _asr_payload()
    mutate(payload)

    with pytest.raises(TranscriptError, match=message):
        parse_asr_output(payload, expected_duration_seconds=4.0)


def test_parse_asr_output_rejects_non_finite_values() -> None:
    payload = _asr_payload()
    payload["tokens"][0]["confidence"] = math.nan

    with pytest.raises(TranscriptError, match="finite"):
        parse_asr_output(payload, expected_duration_seconds=4.0)


def test_parse_asr_output_rejects_a_word_starting_at_the_audio_end() -> None:
    payload = _asr_payload()
    payload["tokens"][-1].update(start_seconds=4.0, end_seconds=4.01)

    with pytest.raises(TranscriptError, match="bounds"):
        parse_asr_output(payload, expected_duration_seconds=4.0)


def test_attribute_words_uses_maximum_overlap_and_keeps_ambiguous_words_unknown() -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)
    activity = {
        "person-a": (TimeRange(0.0, 0.7),),
        "person-b": (TimeRange(0.7, 1.2), TimeRange(1.9, 3.0)),
    }

    attributed = attribute_words(result.words, activity)

    assert [word.speaker_id for word in attributed] == [
        "person-a",
        None,
        "person-b",
        "person-b",
    ]


def test_attribute_words_requires_most_of_the_word_to_be_active() -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)

    attributed = attribute_words(
        result.words,
        {"person-a": (TimeRange(0.1, 0.2),)},
    )

    assert attributed[0].speaker_id is None


def test_attribute_words_keeps_nearly_tied_overlap_unknown() -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)

    attributed = attribute_words(
        result.words,
        {
            "person-a": (TimeRange(0.1, 0.304),),
            "person-b": (TimeRange(0.304, 0.5),),
        },
    )

    assert attributed[0].speaker_id is None


def test_build_cues_respects_speaker_changes_punctuation_and_long_gaps() -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)
    words = attribute_words(
        result.words,
        {
            "person-a": (TimeRange(0.0, 1.1),),
            "person-b": (TimeRange(1.9, 3.0),),
        },
    )

    cues = build_cues(words)

    assert [(cue.speaker_id, cue.text) for cue in cues] == [
        ("person-a", "Hello there."),
        ("person-b", "Welcome back!"),
    ]
    assert cues[0].word_indices == (0, 1)
    assert cues[1].start_seconds == 2.0


def test_transcript_round_trip_validates_source_duration_and_speakers(tmp_path: Path) -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)
    document = create_transcript(
        result,
        {"person-a": (TimeRange(0.0, 3.0),)},
        source_audio_sha256="a" * 64,
    )
    path = tmp_path / "transcript.json"

    save_transcript(path, document)
    loaded = load_transcript(
        path,
        expected_source_audio_sha256="a" * 64,
        expected_speaker_activity_sha256=document.speaker_activity_sha256,
        expected_duration_seconds=4.0,
        known_speaker_ids={"person-a"},
    )

    assert loaded == document
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1

    with pytest.raises(TranscriptError, match="source audio"):
        load_transcript(
            path,
            expected_source_audio_sha256="b" * 64,
            expected_speaker_activity_sha256=document.speaker_activity_sha256,
            expected_duration_seconds=4.0,
            known_speaker_ids={"person-a"},
        )
    with pytest.raises(TranscriptError, match="duration"):
        load_transcript(
            path,
            expected_source_audio_sha256="a" * 64,
            expected_speaker_activity_sha256=document.speaker_activity_sha256,
            expected_duration_seconds=5.0,
            known_speaker_ids={"person-a"},
        )
    with pytest.raises(TranscriptError, match="speaker activity"):
        load_transcript(
            path,
            expected_source_audio_sha256="a" * 64,
            expected_speaker_activity_sha256="f" * 64,
            expected_duration_seconds=4.0,
            known_speaker_ids={"person-a"},
        )

    invalid = replace(
        document,
        words=(replace(document.words[0], speaker_id="missing-person"), *document.words[1:]),
    )
    save_transcript(path, invalid)
    with pytest.raises(TranscriptError, match="unknown speaker"):
        load_transcript(
            path,
            expected_source_audio_sha256="a" * 64,
            expected_speaker_activity_sha256=document.speaker_activity_sha256,
            expected_duration_seconds=4.0,
            known_speaker_ids={"person-a"},
        )


def test_save_transcript_does_not_leave_a_partial_file(tmp_path: Path) -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)
    document = create_transcript(result, {}, source_audio_sha256="c" * 64)
    path = tmp_path / "nested" / "transcript.json"

    save_transcript(path, document)

    assert path.is_file()
    assert not list(path.parent.glob(".transcript.json.*"))


def test_load_transcript_rejects_a_cached_word_at_the_audio_end(tmp_path: Path) -> None:
    result = parse_asr_output(_asr_payload(), expected_duration_seconds=4.0)
    document = create_transcript(result, {}, source_audio_sha256="c" * 64)
    path = tmp_path / "transcript.json"
    save_transcript(path, document)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["words"][-1].update(start_seconds=4.0, end_seconds=4.0005)
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(TranscriptError, match="bounds"):
        load_transcript(
            path,
            expected_source_audio_sha256="c" * 64,
            expected_speaker_activity_sha256=document.speaker_activity_sha256,
            expected_duration_seconds=4.0,
            known_speaker_ids=set(),
        )
