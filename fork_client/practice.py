"""短片段試講使用正式 WebSocket 協定，且不啟動桌面 Client。"""
from __future__ import annotations

import asyncio
from base64 import b64encode
import json
import threading
import time
from uuid import uuid4

from .devices import resolve_input_device
from .settings import server_websocket


SAMPLE_SECONDS = 4
INPUT_RATE = 48_000
CAPTURE_TIMEOUT = SAMPLE_SECONDS + 3
TRANSCRIPTION_TIMEOUT = 30


class DiagnosticError(Exception):
    pass


def microphone_sample(selection, cancelled: threading.Event, report_level) -> bytes:
    """使用日常聽寫的取樣率和聲道數，最多保留四秒音訊。"""
    import numpy as np
    import sounddevice

    try:
        device = resolve_input_device(selection, sounddevice)
        channels = min(2, sounddevice.query_devices(device=device, kind="input")["max_input_channels"])
    except ValueError as exc:
        raise DiagnosticError(f"{exc}。請開啟「錄音與快捷鍵」，重新整理麥克風。") from exc
    frame_limit = SAMPLE_SECONDS * INPUT_RATE
    recorded = np.empty((frame_limit, channels), dtype=np.float32)
    frame_count = 0
    peak = 0.0
    ready = threading.Event()

    def capture(data, _frames, _timing, _status):
        nonlocal frame_count, peak
        if not len(data) or ready.is_set() or cancelled.is_set():
            return
        block = data[:frame_limit - frame_count]
        recorded[frame_count:frame_count + len(block)] = block
        frame_count += len(block)
        block_peak = float(np.max(np.abs(block)))
        peak = max(peak, block_peak)
        report_level(block_peak)
        if frame_count == frame_limit:
            ready.set()

    with sounddevice.InputStream(
        samplerate=INPUT_RATE, blocksize=INPUT_RATE // 20,
        channels=channels, device=device, dtype="float32", callback=capture,
    ):
        deadline = time.monotonic() + CAPTURE_TIMEOUT
        while not cancelled.is_set() and not ready.wait(0.05):
            if time.monotonic() >= deadline:
                raise DiagnosticError("麥克風未能在時限內讀取四秒音訊。")
    if cancelled.is_set():
        return b""
    if peak == 0.0:
        raise DiagnosticError("沒有收到聲音。請確認麥克風已解除靜音，說話時音量條會移動。")
    return np.mean(recorded[::3], axis=1).astype("<f4", copy=False).tobytes()


def replay_sample(sample: bytes, cancelled: threading.Event) -> None:
    """Play the local mic check on the default output, releasing it on stop or timeout."""
    import numpy as np
    import sounddevice

    if cancelled.is_set():
        return
    samples = np.frombuffer(sample, dtype="<f4")
    position = 0
    finished = threading.Event()

    def play_block(output, frames, _timing, _status):
        nonlocal position
        block = samples[position:position + frames]
        output[:len(block), 0] = block
        position += len(block)
        if position == len(samples):
            output[len(block):, 0] = 0
            raise sounddevice.CallbackStop

    with sounddevice.OutputStream(
        samplerate=16_000, channels=1, dtype="float32",
        callback=play_block, finished_callback=finished.set,
    ) as stream:
        deadline = time.monotonic() + CAPTURE_TIMEOUT
        while not finished.wait(0.05):
            if cancelled.is_set():
                stream.abort()
                return
            if time.monotonic() >= deadline:
                stream.abort()
                raise DiagnosticError("回放逾時。請確認系統預設喇叭或耳機仍已連接，再重試。")


async def transcribe_sample(values: dict, sample: bytes, time_start: float, cancelled: threading.Event) -> str:
    """僅讀取本次試講的定稿。離開時關閉獨立連線，讓伺服器清理工作。"""
    from core.protocol import AudioMessage, RecognitionMessage

    message = AudioMessage(
        task_id=uuid4().hex,
        source="mic",
        data=b64encode(sample).decode("ascii"),
        is_final=True,
        time_start=time_start,
        seg_duration=SAMPLE_SECONDS,
        seg_overlap=0,
        context=values["context"],
        language=values["language"],
    )

    async def exchange() -> str:
        async with server_websocket(values["addr"], values["port"]) as socket:
            await socket.send(message.to_json())
            while True:
                result = json.loads(await socket.recv())
                if result.get("task_id") != message.task_id or result.get("is_final") is not True:
                    continue
                if result.get("error_code"):
                    raise DiagnosticError("伺服器回報辨識失敗。請檢查模型是否就緒。")
                text = RecognitionMessage.from_dict(result).text.strip()
                if not text:
                    raise DiagnosticError("伺服器沒有辨識出文字。請說一段完整句子再試一次。")
                return text

    if cancelled.is_set():
        return ""

    task = asyncio.create_task(exchange())
    deadline = time.monotonic() + TRANSCRIPTION_TIMEOUT
    try:
        while not cancelled.is_set():
            done, _ = await asyncio.wait({task}, timeout=0.1)
            if done:
                return task.result()
            if time.monotonic() >= deadline:
                raise DiagnosticError("等候辨識超時。請確認伺服器模型已載入，或稍後重試。")
        return ""
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
