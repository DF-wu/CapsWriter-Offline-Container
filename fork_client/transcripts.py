"""In-memory recovery for finalized desktop dictations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from threading import Lock


@dataclass(frozen=True)
class Transcript:
    number: int
    received: datetime
    original: str
    result: str
    status: str


class TranscriptHistory:
    limit = 10

    def __init__(self):
        self._lock = Lock()
        self._next_number = 1
        self._entries: dict[int, Transcript] = {}

    def begin(self, original: str) -> int | None:
        if not original.strip():
            return None
        with self._lock:
            number = self._next_number
            self._next_number += 1
            self._entries[number] = Transcript(
                number, datetime.now(), original, original, "已收到辨識原文，輸入狀態待確認",
            )
            if len(self._entries) > self.limit:
                del self._entries[next(iter(self._entries))]
            return number

    def finish(self, number: int | None, result: str, status: str) -> None:
        with self._lock:
            entry = self._entries.get(number)
            # A user may clear the list while an LLM or paste is still running.
            if entry is not None:
                self._entries[number] = replace(entry, result=result or entry.original, status=status)

    def snapshot(self) -> tuple[Transcript, ...]:
        with self._lock:
            return tuple(reversed(self._entries.values()))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
