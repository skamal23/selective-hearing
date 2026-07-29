import json
from pathlib import Path

import pytest

from selective_hearing import journal as journal_module
from selective_hearing.journal import JournalCorruptError, StageJournal, StageStateError


def test_completed_stage_is_reusable_only_for_exact_inputs(tmp_path: Path) -> None:
    path = tmp_path / "journal.json"
    journal = StageJournal(path)

    started = journal.begin(
        "extract/person-1/chunk-0003",
        inputs={"audio": "a1", "model": "m1", "parameters": "p1"},
    )
    completed = journal.complete(
        started.key,
        outputs={"wav": "b2"},
    )

    assert completed.status == "complete"
    assert journal.is_reusable(
        started.key,
        inputs={"parameters": "p1", "model": "m1", "audio": "a1"},
    )
    assert not journal.is_reusable(
        started.key,
        inputs={"audio": "changed", "model": "m1", "parameters": "p1"},
    )
    reloaded = StageJournal(path)
    assert reloaded.get(started.key) == completed


@pytest.mark.parametrize("terminal_status", ["failed", "cancelled"])
def test_failed_or_cancelled_stage_can_retry_same_key(
    tmp_path: Path,
    terminal_status: str,
) -> None:
    journal = StageJournal(tmp_path / "journal.json")
    first = journal.begin("normalize", inputs={"source": "a1"})
    if terminal_status == "failed":
        terminal = journal.fail(first.key, "ffmpeg failed")
    else:
        terminal = journal.cancel(first.key, "user cancelled")

    retried = journal.begin("normalize", inputs={"source": "a1"})

    assert terminal.status == terminal_status
    assert retried.status == "running"
    assert retried.attempt == 2


def test_complete_requires_running_attempt(tmp_path: Path) -> None:
    journal = StageJournal(tmp_path / "journal.json")

    with pytest.raises(StageStateError, match="running"):
        journal.complete("missing", outputs={"wav": "a1"})


def test_corrupt_journal_is_rejected_without_being_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "journal.json"
    path.write_text("not json", encoding="utf-8")

    with pytest.raises(JournalCorruptError, match="corrupt"):
        StageJournal(path)

    assert path.read_text(encoding="utf-8") == "not json"


def test_journal_rejects_noninteger_attempt(tmp_path: Path) -> None:
    path = tmp_path / "journal.json"
    path.write_text(
        '{"schema_version":1,"records":{"normalize":{'
        '"status":"complete","attempt":NaN,"inputs":{},"outputs":{},'
        '"started_at_utc":"2026-07-13T12:00:00Z",'
        '"finished_at_utc":"2026-07-13T12:00:01Z","message":null}}}',
        encoding="utf-8",
    )

    with pytest.raises(JournalCorruptError, match="corrupt"):
        StageJournal(path)


def test_interrupted_atomic_replace_preserves_previous_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "journal.json"
    journal = StageJournal(path)
    record = journal.begin("normalize", inputs={"source": "a1"})
    journal.complete(record.key, outputs={"playback": "b1"})
    previous = json.loads(path.read_text(encoding="utf-8"))

    def interrupt_replace(source, destination):
        raise OSError("simulated crash")

    monkeypatch.setattr(journal_module.os, "replace", interrupt_replace)
    with pytest.raises(OSError, match="simulated crash"):
        journal.begin("detect", inputs={"video": "v1"})

    assert json.loads(path.read_text(encoding="utf-8")) == previous
    assert StageJournal(path).is_reusable("normalize", inputs={"source": "a1"})


def test_stage_key_and_hash_maps_are_validated(tmp_path: Path) -> None:
    journal = StageJournal(tmp_path / "journal.json")

    with pytest.raises(ValueError, match="stage key"):
        journal.begin("../outside", inputs={"source": "a1"})
    with pytest.raises(ValueError, match="input"):
        journal.begin("normalize", inputs={"source": ""})
