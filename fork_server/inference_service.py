"""Private ASR, punctuation and alignment service."""

from __future__ import annotations

import asyncio
import base64
import faulthandler
import json
import logging
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .http_api.auth import bearer_token_matches
from .inference_client import MAX_JSON_BYTES, PREFIX, URL_ENV, inference_key


def create_app(loader, key: str, *, manage_models: bool = False, operation_timeout: float | None = None) -> FastAPI:
    from core.server.privacy import transcript_logging
    from core.server.queue_limits import MAX_TASK_AUDIO_BYTES
    from core.server.worker.pipeline import decode_segment

    @asynccontextmanager
    async def lifespan(app):
        try:
            if manage_models:
                await run_in_threadpool(loader.load)
            yield
        finally:
            if manage_models:
                await run_in_threadpool(loader.cleanup)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    busy = asyncio.Lock()

    def authenticate(request):
        if not key or not bearer_token_matches(request.headers.get("authorization"), key):
            raise HTTPException(401, "Invalid Inferencer credential")

    async def read_payload(request):
        async def receive():
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_JSON_BYTES:
                    raise HTTPException(413, "Inferencer request too large")
                body.extend(chunk)
            return json.loads(body)

        try:
            data = await asyncio.wait_for(receive(), timeout=10)
        except asyncio.TimeoutError:
            raise HTTPException(408, "Inferencer request timed out") from None
        except (ValueError, ClientDisconnect, RecursionError):
            raise HTTPException(400, "Invalid Inferencer request") from None
        if not isinstance(data, dict):
            raise HTTPException(400, "Invalid Inferencer request")
        return data

    def run_operation(operation, data):
        # The standalone process runs one operation at a time. CPython's
        # watchdog can terminate it even when native code holds the GIL.
        # Arm and disarm inside the worker so disconnects cannot cancel it.
        if operation_timeout is None:
            return operation(data)
        faulthandler.dump_traceback_later(operation_timeout, exit=True)
        try:
            return operation(data)
        finally:
            faulthandler.cancel_dump_traceback_later()

    async def execute(request, operation):
        authenticate(request)
        if busy.locked():
            raise HTTPException(503, "Inferencer is busy")
        async with busy:
            data = await read_payload(request)
            try:
                return await run_in_threadpool(run_operation, operation, data)
            except HTTPException:
                raise
            except Exception:
                logging.getLogger(__name__).error("Inferencer operation failed")
                raise HTTPException(500, "Inferencer operation failed") from None

    def decode(data):
        source = data.get("source")
        context = data.get("context", "")
        language = data.get("language", "auto")
        log_transcript = data.get("log_transcript", False)
        try:
            pcm = base64.b64decode(data.get("pcm", ""), validate=True)
        except (ValueError, TypeError):
            raise HTTPException(400, "Invalid PCM encoding") from None
        if (
            not 0 < len(pcm) <= MAX_TASK_AUDIO_BYTES or len(pcm) % 4
            or source not in ("file", "mic") or not isinstance(context, str) or len(context) > 8192
            or not isinstance(language, str) or len(language) > 32 or type(log_transcript) is not bool
        ):
            raise HTTPException(400, "Invalid recognition parameters")
        samples = np.frombuffer(pcm, dtype="<f4")
        if not np.isfinite(samples).all():
            raise HTTPException(400, "PCM must contain finite samples")
        with transcript_logging(log_transcript):
            segment = decode_segment(
                loader.recognizer, loader.aligner, samples,
                sample_rate=16000, source=source, context=context, language=language,
            )
        return {
            "text": segment.text,
            "tokens": list(segment.tokens),
            "timestamps": [float(t) for t in segment.timestamps],
        }

    def apply_punctuation(data):
        text = data.get("text")
        if not isinstance(text, str):
            raise HTTPException(400, "Expected text")
        with transcript_logging(False):
            return {"text": loader.punc_model.punctuate(text) if loader.punc_model else text}

    @app.get(PREFIX + "/ready")
    async def ready(request: Request):
        authenticate(request)
        return {"status": "ok"}

    @app.post(PREFIX + "/recognize")
    async def recognize(request: Request):
        return await execute(request, decode)

    @app.post(PREFIX + "/punctuate")
    async def punctuate(request: Request):
        return await execute(request, apply_punctuation)

    return app


def main():
    import uvicorn
    from .bootstrap import apply_env_config
    from .http_api.runtime_config import ConfigError, parse_float_range, parse_int_range

    try:
        if os.environ.get(URL_ENV, "").strip():
            raise ConfigError(f"{URL_ENV} is only for the CapsWriter Server process")
        key = inference_key()
        timeout = parse_float_range(os.environ, "CAPSWRITER_INFERENCE_OPERATION_TIMEOUT", 300.0,
                                    minimum=0.1, maximum=600)
        port = parse_int_range(os.environ, "CAPSWRITER_INFERENCE_PORT", 6018, minimum=1, maximum=65535)
        apply_env_config()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None

    from core.server.worker.model_loader import ModelLoader

    uvicorn.run(
        create_app(ModelLoader(), key, manage_models=True, operation_timeout=timeout),
        host=os.environ.get("CAPSWRITER_INFERENCE_BIND", "127.0.0.1"), port=port,
        access_log=False, workers=1, limit_concurrency=8, timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
