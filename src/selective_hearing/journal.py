from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

StageKey = str
_SCHEMA_VERSION = 1
_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$")
_STATUSES = frozenset({"running", "complete", "failed", "cancelled"})


class JournalCorruptError(ValueError):
    pass


class StageStateError(RuntimeError):
    pass


@dataclass(frozen=True)
class StageRecord:
    key: StageKey
    status: str
    attempt: int
    inputs: Tuple[Tuple[str, str], ...]
    outputs: Tuple[Tuple[str, str], ...]
    started_at_utc: str
    finished_at_utc: Optional[str] = None
    message: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_key(self.key)
        if self.status not in _STATUSES:
            raise ValueError(f"unknown stage status: {self.status}")
        if (
            isinstance(self.attempt, bool)
            or not isinstance(self.attempt, int)
            or self.attempt < 1
        ):
            raise ValueError("stage attempt must be a positive integer")
        _validate_pairs(self.inputs, "input")
        _validate_pairs(self.outputs, "output")
        if not self.started_at_utc:
            raise ValueError("stage start timestamp is required")
        if self.status == "running" and self.finished_at_utc is not None:
            raise ValueError("running stage cannot have a finish timestamp")
        if self.status != "running" and not self.finished_at_utc:
            raise ValueError("terminal stage requires a finish timestamp")


class StageJournal:
    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self._records = self._load() if self.path.exists() else {}

    def get(self, key: StageKey) -> Optional[StageRecord]:
        _validate_key(key)
        return self._records.get(key)

    def begin(self, key: StageKey, *, inputs: Mapping[str, str]) -> StageRecord:
        _validate_key(key)
        input_pairs = _mapping_pairs(inputs, "input")
        previous = self._records.get(key)
        record = StageRecord(
            key=key,
            status="running",
            attempt=1 if previous is None else previous.attempt + 1,
            inputs=input_pairs,
            outputs=(),
            started_at_utc=_utc_now(),
        )
        self._commit(record)
        return record

    def complete(self, key: StageKey, *, outputs: Mapping[str, str]) -> StageRecord:
        return self._finish(key, "complete", outputs=outputs)

    def fail(self, key: StageKey, message: str) -> StageRecord:
        return self._finish(key, "failed", message=message)

    def cancel(self, key: StageKey, message: str = "cancelled") -> StageRecord:
        return self._finish(key, "cancelled", message=message)

    def is_reusable(self, key: StageKey, *, inputs: Mapping[str, str]) -> bool:
        _validate_key(key)
        expected = _mapping_pairs(inputs, "input")
        record = self._records.get(key)
        return record is not None and record.status == "complete" and record.inputs == expected

    def _finish(
        self,
        key: StageKey,
        status: str,
        *,
        outputs: Optional[Mapping[str, str]] = None,
        message: Optional[str] = None,
    ) -> StageRecord:
        _validate_key(key)
        previous = self._records.get(key)
        if previous is None or previous.status != "running":
            raise StageStateError(f"stage {key!r} has no running attempt")
        if message is not None and not message.strip():
            raise ValueError("stage message must not be empty")
        record = StageRecord(
            key=key,
            status=status,
            attempt=previous.attempt,
            inputs=previous.inputs,
            outputs=_mapping_pairs(outputs or {}, "output"),
            started_at_utc=previous.started_at_utc,
            finished_at_utc=_utc_now(),
            message=message,
        )
        self._commit(record)
        return record

    def _commit(self, record: StageRecord) -> None:
        records = dict(self._records)
        records[record.key] = record
        self._persist(records)
        self._records = records

    def _persist(self, records: Mapping[StageKey, StageRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "records": {
                key: _record_payload(record) for key, record in sorted(records.items())
            },
        }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(payload, output, indent=2, sort_keys=True, allow_nan=False)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.path)
            _fsync_directory(self.path.parent)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    def _load(self) -> Dict[StageKey, StageRecord]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != _SCHEMA_VERSION:
                raise JournalCorruptError("Journal has an unsupported schema version")
            raw_records = payload["records"]
            if not isinstance(raw_records, dict):
                raise JournalCorruptError("Journal records must be an object")
            records = {}
            for key, raw in raw_records.items():
                records[str(key)] = _parse_record(str(key), raw)
            return records
        except JournalCorruptError:
            raise
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise JournalCorruptError(f"Processing journal is corrupt: {self.path}") from error


def _record_payload(record: StageRecord) -> dict:
    return {
        "status": record.status,
        "attempt": record.attempt,
        "inputs": dict(record.inputs),
        "outputs": dict(record.outputs),
        "started_at_utc": record.started_at_utc,
        "finished_at_utc": record.finished_at_utc,
        "message": record.message,
    }


def _parse_record(key: StageKey, raw: object) -> StageRecord:
    if not isinstance(raw, dict):
        raise JournalCorruptError("Journal stage records must be objects")
    inputs = raw["inputs"]
    outputs = raw["outputs"]
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise JournalCorruptError("Journal hashes must be objects")
    return StageRecord(
        key=key,
        status=str(raw["status"]),
        attempt=raw["attempt"],
        inputs=_mapping_pairs(inputs, "input"),
        outputs=_mapping_pairs(outputs, "output"),
        started_at_utc=str(raw["started_at_utc"]),
        finished_at_utc=(
            None if raw.get("finished_at_utc") is None else str(raw["finished_at_utc"])
        ),
        message=None if raw.get("message") is None else str(raw["message"]),
    )


def _mapping_pairs(values: Mapping[str, str], label: str) -> Tuple[Tuple[str, str], ...]:
    if not isinstance(values, Mapping):
        raise ValueError(f"stage {label}s must be a mapping")
    pairs = tuple(sorted(values.items()))
    _validate_pairs(pairs, label)
    return pairs


def _validate_pairs(values: Tuple[Tuple[str, str], ...], label: str) -> None:
    names = []
    for name, value in values:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"stage {label} name must be a non-empty string")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"stage {label} hash must be a non-empty string")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"stage {label} names must be unique")


def _validate_key(key: StageKey) -> None:
    if not isinstance(key, str) or not _KEY_PATTERN.fullmatch(key) or ".." in key.split("/"):
        raise ValueError("stage key must be a safe slash-separated identifier")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
