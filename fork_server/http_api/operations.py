"""Bounded operational telemetry without request bodies or user text."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import time


@dataclass
class Bucket:
    start: int
    succeeded: int = 0
    failed: int = 0
    elapsed_ms: float = 0

    def payload(self) -> dict:
        values = asdict(self)
        values["mean_ms"] = round(self.elapsed_ms / self.succeeded) if self.succeeded else None
        del values["elapsed_ms"]
        return values


class Operations:
    bucket_seconds = 60
    history_size = 60

    def __init__(self) -> None:
        self.started = time.time()
        self.clock_started = time.monotonic()
        self.buckets: deque[Bucket] = deque(maxlen=self.history_size)
        self.events: deque[dict] = deque(maxlen=100)
        self.last_ready = None
        self.succeeded = 0
        self.failed = 0
        self.event("server", "http_started")

    def event(self, source: str, code: str, *, level: str = "info", status: int | None = None) -> None:
        self.events.append({"time": time.time(), "level": level, "source": source, "code": code, "status": status})

    def transcription(self, status: int, elapsed: float) -> None:
        start = int(time.time()) // self.bucket_seconds * self.bucket_seconds
        if not self.buckets or self.buckets[-1].start != start:
            self.buckets.append(Bucket(start))
        bucket = self.buckets[-1]
        if 200 <= status < 300:
            self.succeeded += 1
            bucket.succeeded += 1
            bucket.elapsed_ms += elapsed * 1000
            return
        self.failed += 1
        bucket.failed += 1
        self.event("transcription", "request_failed", level="error" if status >= 500 else "warning", status=status)

    def readiness_changed(self, status: str) -> None:
        if status != self.last_ready:
            self.last_ready = status
            self.event("server", "ready" if status == "ok" else "degraded",
                       level="info" if status == "ok" else "warning")

    def snapshot(self, admission) -> dict:
        now = int(time.time()) // self.bucket_seconds * self.bucket_seconds
        floor = max(now - (self.history_size - 1) * self.bucket_seconds,
                    int(self.started) // self.bucket_seconds * self.bucket_seconds)
        history = {bucket.start: bucket for bucket in self.buckets}
        return {
            "uptime_seconds": int(time.monotonic() - self.clock_started),
            "admission": {
                "active": admission.active, "waiting": admission.waiting,
                "max_active": admission.max_active, "max_pending": admission.max_pending,
            },
            "totals": {"succeeded": self.succeeded, "failed": self.failed},
            "metrics": [history.get(start, Bucket(start)).payload()
                        for start in range(floor, now + 1, self.bucket_seconds)],
            "events": list(reversed(self.events)),
        }


class ObserveTranscriptions:
    """Observe ASGI status after admission and request-size handlers."""

    def __init__(self, app, operations: Operations) -> None:
        self.app = app
        self.operations = operations

    async def __call__(self, scope, receive, send) -> None:
        if (scope["type"] != "http" or scope["path"] != "/v1/audio/transcriptions"
                or scope["method"] != "POST"):
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        status = 500

        async def observe(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, observe)
        finally:
            if status != 401:
                self.operations.transcription(status, time.monotonic() - started)
