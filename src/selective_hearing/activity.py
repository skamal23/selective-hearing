from __future__ import annotations

from typing import Sequence

from .domain import TimeRange


def is_speaking(activity: Sequence[TimeRange], time_seconds: float) -> bool:
    if not activity or time_seconds < 0:
        return False

    low = 0
    high = len(activity)
    while low < high:
        middle = (low + high) // 2
        if activity[middle].start_seconds <= time_seconds:
            low = middle + 1
        else:
            high = middle

    index = low - 1
    return index >= 0 and time_seconds < activity[index].end_seconds
