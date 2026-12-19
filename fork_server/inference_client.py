"""Client for CapsWriter's private, versioned segment inference interface."""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
from urllib.parse import urlsplit

from .http_api.runtime_config import ConfigError, parse_float_range


URL_ENV = "CAPSWRITER_INFERENCE_URL"
KEY_ENV = "CAPSWRITER_INFERENCE_KEY"
PREFIX = "/internal/v1"
MAX_JSON_BYTES = 6 * 1024 * 1024


def inference_key() -> str:
    key = os.environ.get(KEY_ENV, "")
    if not key or len(key) > 1024 or any(not 33 <= ord(ch) <= 126 for ch in key):
        raise ConfigError(f"{KEY_ENV} must be a non-empty ASCII Bearer token")
    return key


class InferenceClient:
    def __init__(self, url: str):
        try:
            address = urlsplit(url)
            port = address.port
        except ValueError:
            raise ConfigError(f"{URL_ENV} must be an HTTP(S) origin") from None
        if (
            address.scheme not in {"http", "https"} or not address.hostname
            or address.username is not None or (port is not None and not 1 <= port <= 65535)
            or address.path not in {"", "/"} or address.query or address.fragment
            or any(ord(ch) <= 32 for ch in url)
        ):
            raise ConfigError(f"{URL_ENV} must be an HTTP(S) origin")
        self.host, self.port = address.hostname, port
        self.connection_type = (
            http.client.HTTPSConnection if address.scheme == "https" else http.client.HTTPConnection
        )
        self.key = inference_key()
        self.timeout = parse_float_range(
            os.environ, "CAPSWRITER_INFERENCE_TIMEOUT", 310.0, minimum=0.1, maximum=600,
        )

    @classmethod
    def configured(cls) -> InferenceClient | None:
        url = os.environ.get(URL_ENV, "").strip()
        return cls(url) if url else None

    def _request(self, path, payload=None, *, timeout=None):
        connection = self.connection_type(self.host, self.port, timeout=timeout or self.timeout)
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        try:
            method = "GET" if payload is None else "POST"
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            connection.request(method, PREFIX + path, body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"Inferencer returned HTTP {response.status}")
                raw = response.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise RuntimeError("Inferencer returned an oversized response")
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise RuntimeError("Inferencer returned an invalid response")
            return result
        except (OSError, http.client.HTTPException, ValueError):
            raise RuntimeError("Inferencer request failed") from None
        finally:
            connection.close()

    def ready(self) -> bool:
        try:
            return self._request("/ready", timeout=1).get("status") == "ok"
        except RuntimeError:
            return False

    def recognize(self, samples, *, sample_rate, source, context, language, log_transcript):
        from core.server.engines.base import RecognitionResult

        if sample_rate != 16000:
            raise ValueError("Inferencer requires 16 kHz PCM")
        payload = self._request("/recognize", {
            "pcm": base64.b64encode(samples.astype("<f4", copy=False).tobytes()).decode("ascii"),
            "source": source,
            "context": context,
            "language": language,
            "log_transcript": log_transcript,
        })
        text, tokens, times = (payload.get(name) for name in ("text", "tokens", "timestamps"))
        if (
            not isinstance(text, str) or not isinstance(tokens, list)
            or not isinstance(times, list) or len(tokens) != len(times)
            or any(not isinstance(token, str) for token in tokens)
            or any(type(t) not in (int, float) or not 0 <= t < math.inf for t in times)
        ):
            raise RuntimeError("Inferencer returned invalid recognition data")
        return RecognitionResult(text=text, tokens=tokens, timestamps=times)

    def punctuate(self, text: str) -> str:
        result = self._request("/punctuate", {"text": text}).get("text")
        if not isinstance(result, str):
            raise RuntimeError("Inferencer returned invalid punctuation data")
        return result

    def cleanup(self):
        # Connections are scoped to individual requests.
        pass
