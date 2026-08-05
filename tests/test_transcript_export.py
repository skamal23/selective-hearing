from __future__ import annotations

import json

import pytest

from selective_hearing.domain import TimeRange
from selective_hearing.transcript import create_transcript, parse_asr_output
from selective_hearing.transcript_export import TranscriptExportError, render_transcript


def _document():
    result = parse_asr_output(
        {
            "schema_version": 1,
            "engine": "FluidAudio",
            "engine_version": "revision",
            "model": "parakeet-v3",
            "duration_seconds": 65.0,
            "processing_seconds": 1.0,
            "tokens": [
                {
                    "text": "First",
                    "start_seconds": 1.0,
                    "end_seconds": 1.4,
                    "confidence": 0.9,
                },
                {
                    "text": " line.",
                    "start_seconds": 1.4,
                    "end_seconds": 1.8,
                    "confidence": 0.9,
                },
                {
                    "text": "Second",
                    "start_seconds": 61.0,
                    "end_seconds": 61.4,
                    "confidence": 0.9,
                },
                {
                    "text": " line.",
                    "start_seconds": 61.4,
                    "end_seconds": 61.8,
                    "confidence": 0.9,
                },
            ],
        },
        expected_duration_seconds=65.0,
    )
    return create_transcript(
        result,
        {
            "person-a": (TimeRange(0.0, 2.0),),
            "person-b": (TimeRange(60.0, 63.0),),
        },
        source_audio_sha256="d" * 64,
    )


def test_plain_text_export_has_speaker_labels_and_timestamps() -> None:
    rendered = render_transcript(
        _document(),
        "txt",
        labels={"person-a": "Alice", "person-b": "Bob"},
    )

    assert rendered == "[00:01] Alice: First line.\n\n[01:01] Bob: Second line.\n"


def test_webvtt_export_is_monotonic_and_can_filter_one_person() -> None:
    rendered = render_transcript(
        _document(),
        "vtt",
        labels={"person-a": "Alice", "person-b": "Bob"},
        speaker_id="person-b",
    )

    assert rendered.startswith("WEBVTT\n\n")
    assert "00:01:01.000 --> 00:01:01.800" in rendered
    assert "Bob: Second line." in rendered
    assert "Alice" not in rendered


def test_json_export_preserves_words_and_filters_cues() -> None:
    rendered = render_transcript(
        _document(),
        "json",
        labels={"person-a": "Alice", "person-b": "Bob"},
        speaker_id="person-b",
    )
    payload = json.loads(rendered)

    assert payload["speaker_labels"] == {"person-a": "Alice", "person-b": "Bob"}
    assert [item["speaker_id"] for item in payload["cues"]] == ["person-b"]
    assert [item["text"] for item in payload["words"]] == ["Second", "line."]
    assert payload["cues"][0]["word_indices"] == [0, 1]


def test_export_rejects_unknown_format_and_speaker() -> None:
    with pytest.raises(TranscriptExportError, match="format"):
        render_transcript(_document(), "pdf", labels={})
    with pytest.raises(TranscriptExportError, match="speaker"):
        render_transcript(_document(), "txt", labels={}, speaker_id="missing")


def test_export_allows_a_known_speaker_with_no_attributed_words() -> None:
    rendered = render_transcript(
        _document(),
        "vtt",
        labels={"person-a": "Alice", "person-b": "Bob", "person-c": "Carol"},
        speaker_id="person-c",
    )

    assert rendered == "WEBVTT\n"
