"""Run full-audio Qwen3-ASR and Cohere GGUF checkpoints with CrispASR on loopback."""
from __future__ import annotations

import http.client
import io
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
from typing import BinaryIO
import wave

import numpy as np
from fork_server import native_macos
from fork_server.cohere import cohere_language, word_timings

from ..queue_limits import MAX_TASK_AUDIO_SECONDS
from ..schema import NativeTranscription
from .base import BaseASREngine, EngineCapabilities, RecognitionStream
from .language import ENGINE_QWEN_ASR, get_language


LOOPBACK = "127.0.0.1"
SAMPLE_RATE = 16000
MAX_RESPONSE_BYTES = 1024 * 1024
# A native request returns all cues or JSON segments in one response. Allow
# about 1 KiB/s at the four-hour API ceiling, with room for the transcript.
# Keep probes and ordinary segment decodes on the smaller per-request budget.
MAX_NATIVE_RESPONSE_BYTES = 16 * 1024 * 1024
_CUDA_INIT_LINE = b"crispasr_init_gpu_backend: using preferred GPU backend: CUDA0"
_VULKAN_INIT_LINE = b"crispasr_init_gpu_backend: using preferred GPU backend: Vulkan0"
_CUDA_LIBRARY_DIRS = (
    "/opt/capswriter/crisp-cuda/nvidia/cuda_runtime/lib",
    "/opt/capswriter/crisp-cuda/nvidia/cublas/lib",
    "/usr/local/nvidia/lib64",
    "/usr/local/nvidia/lib",
)
# A timed-out or force-stopped CapsWriter worker must also release the model
# process. Set Linux's parent-death signal before exec, without preexec_fn in the
# multiprocessing worker. The PID check covers a parent exit before prctl.
_PARENT_DEATH_SHIM = """
import ctypes
import os
import signal
import sys

parent_pid = int(sys.argv[1])
if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    sys.exit("Could not set the CrispASR parent-death signal")
if os.getppid() != parent_pid:
    sys.exit("CapsWriter worker exited")
os.execv(sys.argv[2], sys.argv[2:])
"""


class _CrispHTTPError(RuntimeError):
    def __init__(self, status: int):
        super().__init__(f"CrispASR runtime returned HTTP {status}")
        self.status = status


def _confirm_cuda_init(stderr: BinaryIO, confirmed: threading.Event) -> None:
    """CrispASR 0.8.55 can fall back even with an explicit CUDA preference."""
    with stderr:
        at_line_start = True
        while fragment := stderr.readline(4096):
            if at_line_start and fragment in (
                _CUDA_INIT_LINE + b"\n", _CUDA_INIT_LINE + b" (via registry 'CUDA')\n",
            ):
                confirmed.set()
                break
            at_line_start = fragment.endswith(b"\n")
        # Discard all later output, including request logs, without filling the pipe.
        while stderr.read(65536):
            pass


def _confirm_vulkan_init(stderr: BinaryIO, confirmed: threading.Event, device: str, trace: bool) -> None:
    """Confirm the masked adapter and the backend that actually initialized."""
    prefix = f"ggml_vulkan: 0 = {device} (MoltenVK) |".encode("ascii")
    selected = initialized = False
    at_line_start = True
    with stderr:
        while line := stderr.readline(4096):
            if at_line_start and line.endswith(b"\n"):
                selected |= line.startswith(prefix)
                initialized |= line.rstrip(b"\r\n") in (
                    _VULKAN_INIT_LINE, _VULKAN_INIT_LINE + b" (via registry 'Vulkan')",
                )
                if selected and initialized and not confirmed.is_set():
                    print(f"CrispASR initialized Vulkan0 on {device} (MoltenVK).", file=sys.stderr, flush=True)
                    confirmed.set()
                if trace and line.lstrip().startswith((b"## SPLIT #", b"MUL_MAT", b"Total time:", b"ggml_vulkan memory:")):
                    print(line.decode("ascii", "replace").rstrip(), file=sys.stderr, flush=True)
            at_line_start = line.endswith(b"\n")


class _FullAudioStream(RecognitionStream):
    def __init__(self):
        super().__init__(SAMPLE_RATE)
        self.audio = None

    def accept_waveform(self, sample_rate: int, audio: np.ndarray):
        if sample_rate != SAMPLE_RATE or audio.ndim != 1:
            raise ValueError("CrispASR requires 16 kHz mono PCM")
        if audio.size > int(SAMPLE_RATE * MAX_TASK_AUDIO_SECONDS):
            raise ValueError("CrispASR received an oversized audio segment")
        self.audio = audio


def _wav_bytes(audio: np.ndarray) -> bytes:
    finite = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(finite, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _multipart_parts(fields: dict[str, str]) -> tuple[str, bytes, bytes]:
    boundary = secrets.token_hex(24)
    parts = []
    for name, value in fields.items():
        parts.extend((
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
            value.encode("utf-8"),
            b"\r\n",
        ))
    parts.extend((
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode(),
    ))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts), f"\r\n--{boundary}--\r\n".encode()


def _multipart(fields: dict[str, str], audio: bytes) -> tuple[str, bytes]:
    content_type, prefix, suffix = _multipart_parts(fields)
    return content_type, b"".join((prefix, audio, suffix))


def _file_body(prefix: bytes, audio: BinaryIO, suffix: bytes) -> Iterable[bytes]:
    yield prefix
    while chunk := audio.read(64 * 1024):
        yield chunk
    yield suffix


class CrispASREngine(BaseASREngine):
    """Persistent runtime for GGUFs that contain the complete audio model."""

    def __init__(
        self,
        model_path: Path,
        runtime_path: Path,
        *,
        backend: str = "cpu",
        cohere: bool = False,
        transcript_mode: str = "verbatim",
        threads: int = 4,
        vulkan_device: tuple[int, str] | None = None,
        vulkan_trace: bool = False,
        chunk_size: float = 30.0,
        startup_timeout: float = 180.0,
        request_timeout: float = 300.0,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        eager: bool = True,
    ):
        super().__init__(None)
        self.cohere = cohere
        self.transcript_mode = transcript_mode
        self.threads = threads
        self.architecture = "cohere_v2" if cohere else "qwen3"
        self.model_name = "Cohere Transcribe 2" if cohere else "Qwen3-ASR"
        self.model_path = Path(model_path).absolute()
        self.runtime_path = Path(runtime_path).absolute()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"{self.model_name} GGUF missing: {self.model_path}")
        if not self.runtime_path.is_file():
            raise FileNotFoundError(f"CrispASR executable missing: {self.runtime_path}")
        if backend not in {"cpu", "cuda", "vulkan"}:
            raise ValueError("CrispASR backend must be cpu, cuda or vulkan")
        if backend == "vulkan" and (sys.platform != "darwin" or vulkan_device is None):
            raise ValueError("Vulkan requires the native macOS launcher and a probed Radeon.")
        self.backend = backend
        self.vulkan_device = vulkan_device
        self.vulkan_trace = vulkan_trace
        if not math.isfinite(chunk_size) or not 1 <= chunk_size <= MAX_TASK_AUDIO_SECONDS:
            raise ValueError(f"CrispASR chunk size must be 1 to {MAX_TASK_AUDIO_SECONDS:g} seconds")
        if not all(math.isfinite(value) and value > 0 for value in (startup_timeout, request_timeout)):
            raise ValueError("CrispASR timeouts must be finite and positive")
        if not math.isfinite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("CrispASR temperature must be between 0 and 2")
        if max_tokens is not None and (
            type(max_tokens) is not int or not 1 <= max_tokens <= 4096
        ):
            raise ValueError("CrispASR max tokens must be an integer between 1 and 4096")
        self.chunk_size = int(chunk_size)
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._process: subprocess.Popen | None = None
        self._port = 0
        self._api_key = ""
        self._closed = False
        self._native_macos = native_macos.active()
        if eager:
            self._start()

    @property
    def capabilities(self) -> list[EngineCapabilities]:
        caps = [EngineCapabilities.ASR, EngineCapabilities.PUNC]
        if self.cohere:
            caps.append(EngineCapabilities.TIMESTAMPS)
        return caps

    def create_stream(self, hotwords: str | None = None) -> _FullAudioStream:
        return _FullAudioStream()

    def _request(
        self,
        method: str,
        path: str,
        timeout: float,
        *,
        body: bytes | Iterable[bytes] | None = None,
        content_type: str | None = None,
        content_length: int | None = None,
        text_response: bool = False,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> dict | str:
        connection = http.client.HTTPConnection(LOOPBACK, self._port, timeout=timeout)
        try:
            headers = {"Authorization": f"Bearer {self._api_key}"}
            if content_type:
                headers["Content-Type"] = content_type
            if content_length is not None:
                headers["Content-Length"] = str(content_length)
            connection.request(method, path, body, headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise _CrispHTTPError(response.status)
                # Read one extra byte to reject overflow even without Content-Length.
                payload = response.read(max_response_bytes + 1)
                if len(payload) > max_response_bytes:
                    raise RuntimeError("CrispASR runtime response exceeded its size limit")
                try:
                    if text_response:
                        return payload.decode("utf-8")
                    result = json.loads(payload, parse_constant=_invalid_json_constant)
                except (UnicodeError, ValueError):
                    raise RuntimeError("CrispASR runtime returned invalid JSON") from None
                if not isinstance(result, dict):
                    raise RuntimeError("CrispASR runtime returned an invalid response")
                return result
        finally:
            connection.close()

    def _start(self, cancelled=None) -> None:
        if self._native_macos:
            self._stop_process()
        with socket.socket() as reservation:
            reservation.bind((LOOPBACK, 0))
            self._port = reservation.getsockname()[1]
        self._api_key = secrets.token_hex(32)
        cuda_init = threading.Event() if self.backend == "cuda" else None
        vulkan_init = threading.Event() if self.backend == "vulkan" else None
        argv = [
            str(self.runtime_path),
            "--server",
            "--backend", self.architecture,
            *(["--transcript-mode", self.transcript_mode, "--threads", str(self.threads)] if self.cohere else []),
            "-m", str(self.model_path),
            "--host", LOOPBACK,
            "--port", str(self._port),
            *(["--gpu-backend", self.backend, "--device", "0"] if cuda_init or vulkan_init else ["--no-gpu"]),
            "--lid-backend", "off",
            "--language", "auto",
        ]
        if sys.platform.startswith("linux"):
            argv = [sys.executable, "-c", _PARENT_DEATH_SHIM, str(os.getpid()), *argv]
        elif self._native_macos:
            shim = Path(native_macos.__file__).with_name("native_macos_child.py")
            argv = [sys.executable, "-I", "-B", str(shim), *argv]
        environment = {
            name: value for name, value in os.environ.items()
            if not name.startswith("CRISPASR_")
        }
        environment["CRISPASR_API_KEYS"] = self._api_key
        if vulkan_init:
            physical_index, device_name = self.vulkan_device
            environment["GGML_VK_VISIBLE_DEVICES"] = str(physical_index)
            environment["CRISPASR_CORE_ATTN_EAGER_F32"] = "1"
            if self.vulkan_trace:
                environment.update(GGML_SCHED_DEBUG="2", GGML_VK_PERF_LOGGER="1",
                                   GGML_VK_PERF_LOGGER_FREQUENCY="1", GGML_VK_MEMORY_LOGGER="1")
        if sys.platform.startswith("linux"):
            # Avoid loading an ABI-incompatible ggml selected for split Qwen.
            library_dirs = [str(self.runtime_path.parent)]
            if cuda_init:
                library_dirs.extend(_CUDA_LIBRARY_DIRS)
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_dirs)
        self._process = subprocess.Popen(
            argv,
            env=environment,
            stdin=subprocess.PIPE if self._native_macos else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE if cuda_init or vulkan_init else subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + self.startup_timeout
        try:
            if self._native_macos:
                print(f"CrispASR loopback port {self._port}.", file=sys.stderr, flush=True)
            if cuda_init:
                threading.Thread(
                    target=_confirm_cuda_init, args=(self._process.stderr, cuda_init),
                    name="crispasr-stderr", daemon=True,
                ).start()
            if vulkan_init:
                threading.Thread(
                    target=_confirm_vulkan_init,
                    args=(self._process.stderr, vulkan_init, device_name, self.vulkan_trace),
                    name="crispasr-stderr", daemon=True,
                ).start()
            while (remaining := deadline - time.monotonic()) > 0:
                if cancelled is not None and cancelled():
                    raise RuntimeError("CrispASR request was cancelled while loading its model")
                status = self._process.poll()
                if status is not None:
                    raise RuntimeError(
                        f"CrispASR exited while loading the {self.model_name} model (code {status}). "
                        "Check the executable and full-audio GGUF compatibility."
                    )
                try:
                    models = self._request("GET", "/v1/models", min(0.5, remaining))
                except (OSError, http.client.HTTPException):
                    time.sleep(min(0.1, remaining))
                    continue
                except _CrispHTTPError:
                    raise RuntimeError("Could not authenticate the local CrispASR runtime") from None

                if models.get("data") != [{
                    "id": str(self.model_path),
                    "object": "model",
                    "owned_by": "crispasr",
                    "backend": self.architecture,
                }]:
                    raise RuntimeError(f"CrispASR reported an unexpected {self.model_name} model")
                if cuda_init and not cuda_init.wait(min(1.0, max(0.0, deadline - time.monotonic()))):
                    raise RuntimeError(
                        "CrispASR did not initialize CUDA0. Check the NVIDIA driver "
                        "and container GPU access."
                    )
                if vulkan_init and not vulkan_init.wait(min(1.0, max(0.0, deadline - time.monotonic()))):
                    raise RuntimeError("CrispASR did not confirm Vulkan0 on the selected Radeon.")
                return
            raise TimeoutError(f"CrispASR did not load the {self.model_name} model within {self.startup_timeout:g}s")
        except BaseException:
            self._stop_process()
            raise

    def _stop_process(self) -> None:
        process = self._process
        if process is None:
            return
        if self._native_macos:
            process.stdin.close()
            # The supervisor owns and reaps the actual runtime.
            process.wait(timeout=2)
            self._process = None
            return
        self._process = None
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)

    def decode_stream(
        self,
        stream: _FullAudioStream,
        context: str | None = None,
        language: str | None = None,
        **kwargs,
    ):
        if self._closed:
            raise RuntimeError("CrispASR runtime is closed")
        if stream.audio is None or stream.audio.size == 0:
            return
        if self._process is None or self._process.poll() is not None:
            self._start()
        timed = self.cohere and kwargs.get("source") != "mic"
        fields = self._transcription_fields(context, language, "verbose_json" if timed else "json", self.temperature)
        if timed:
            fields["timestamp_granularities[]"] = "word"
        content_type, body = _multipart(fields, _wav_bytes(stream.audio))
        try:
            result = self._request(
                "POST", "/v1/audio/transcriptions", self.request_timeout,
                body=body, content_type=content_type,
            )
        except (OSError, http.client.HTTPException) as exc:
            # A timed-out decode can still be running in native code. Stop the
            # runtime so it cannot block the next job and restart on demand.
            self._stop_process()
            error = "timed out" if isinstance(exc, TimeoutError) else "lost its local connection"
            raise RuntimeError(f"CrispASR runtime {error} during transcription") from None
        text = result.get("text")
        if not isinstance(text, str):
            raise RuntimeError("CrispASR runtime response did not contain transcription text")
        stream.result.text = text
        stream.result.duration = stream.audio.size / SAMPLE_RATE
        if timed:
            stream.result.tokens, stream.result.timestamps = word_timings(result, stream.result.duration)

    def _transcription_fields(self, context, language, response_format, temperature) -> dict[str, str]:
        if self.cohere:
            return {
                "language": cohere_language(language),
                "response_format": response_format,
                "chunk_seconds": str(min(self.chunk_size, 35)),
            }
        # The pinned runtime accepts spelled-out language names for Qwen3 and
        # passes them verbatim to the model. This covers names absent in its
        # internal ISO lookup, such as Cantonese and Filipino.
        requested_language = get_language(ENGINE_QWEN_ASR, language) if language else None
        fields = {
            "language": requested_language or "auto",
            "response_format": response_format,
            "chunk_seconds": str(self.chunk_size),
            "temperature": str(temperature),
        }
        if context:
            fields["context"] = context
        if self.max_tokens is not None:
            fields["max_tokens"] = str(self.max_tokens)
        return fields

    def transcribe_native(self, native: NativeTranscription, *, context, language, cancelled,
                          deadline_monotonic: float | None = None) -> dict | str:
        if self._closed or cancelled():
            raise RuntimeError("CrispASR request was cancelled")
        if self._process is None or self._process.poll() is not None:
            self._start(cancelled=cancelled)
        timeout = self.request_timeout
        if deadline_monotonic is not None:
            timeout = deadline_monotonic - time.monotonic()
            if timeout <= 0:
                raise TimeoutError("CrispASR transcription deadline expired")
        temperature = self.temperature if native.temperature is None else native.temperature
        fields = self._transcription_fields(context, language, native.response_format, temperature)
        if native.response_format == "diarized_json":
            fields.update(diarize="true", diarize_method="energy")
        content_type, prefix, suffix = _multipart_parts(fields)
        finished = threading.Event()

        def stop_when_cancelled():
            while not finished.wait(0.05):
                if cancelled():
                    self._stop_process()
                    return

        watcher = threading.Thread(target=stop_when_cancelled, name="crispasr-request", daemon=True)
        watcher.start()
        try:
            try:
                with open(native.wav_path, "rb") as audio:
                    audio_size = os.fstat(audio.fileno()).st_size
                    payload = self._request(
                        "POST", "/v1/audio/transcriptions", timeout,
                        body=_file_body(prefix, audio, suffix),
                        content_type=content_type, content_length=len(prefix) + audio_size + len(suffix),
                        text_response=native.response_format in {"text", "srt", "vtt"},
                        max_response_bytes=MAX_NATIVE_RESPONSE_BYTES,
                    )
            finally:
                finished.set()
                watcher.join()
        except (OSError, http.client.HTTPException):
            self._stop_process()
            raise RuntimeError("CrispASR native request stopped before completion") from None
        if isinstance(payload, dict) and not isinstance(payload.get("text"), str):
            raise RuntimeError("CrispASR runtime response did not contain transcription text")
        return payload

    def cleanup(self):
        self._closed = True
        self._stop_process()


def _invalid_json_constant(value: str):
    raise ValueError(f"Invalid native JSON constant {value}")
