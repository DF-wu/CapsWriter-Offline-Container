"""Own the optional CrispASR subprocess dedicated to whole-file requests."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import threading

from .audio_decoder import _await_cleanup_task


class NativeRecognizer:
    def __init__(self):
        self.slot = asyncio.Lock()
        self._engine = None
        # The Linux parent-death signal tracks the thread that spawned CrispASR.
        # Keep that thread alive until we have shut down and reaped the engine.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="crispasr-native")

    def _transcribe(self, native, *, context, language, deadline, cancelled):
        if self._engine is None:
            from core.server.engines.qwen_full_gguf import QwenFullGGUFEngine
            from fork_server.qwen_override import (
                configured_qwen_override, crisp_runtime_path, full_gguf_backend, full_gguf_decode_options,
            )

            override = configured_qwen_override()
            self._engine = QwenFullGGUFEngine(
                override.model_path, crisp_runtime_path(), backend=full_gguf_backend(),
                eager=False, **full_gguf_decode_options(),
            )
        return self._engine.transcribe_native(
            native, context=context, language=language, deadline_monotonic=deadline,
            cancelled=cancelled,
        )

    async def transcribe(self, native, *, context, language, deadline):
        cancel = threading.Event()
        operation = partial(
            self._transcribe, native, context=context, language=language,
            deadline=deadline, cancelled=cancel.is_set,
        )
        inference = asyncio.get_running_loop().run_in_executor(self._executor, operation)
        try:
            return await asyncio.shield(inference)
        except asyncio.CancelledError:
            cancel.set()
            await _await_cleanup_task(asyncio.gather(inference, return_exceptions=True))
            raise

    async def close(self):
        async with self.slot:
            try:
                if self._engine is not None:
                    await asyncio.get_running_loop().run_in_executor(self._executor, self._engine.cleanup)
                    self._engine = None
            finally:
                self._executor.shutdown(wait=False)
