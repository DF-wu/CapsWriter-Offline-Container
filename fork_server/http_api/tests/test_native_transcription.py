"""Native long files share admission and the worker without entering the PCM queue."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

SERVER_DEPS_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("fastapi", "httpx", "multipart"))

if SERVER_DEPS_AVAILABLE:
    from fastapi.testclient import TestClient

    from core.server.schema import Result
    from fork_server.http_api import api


@unittest.skipUnless(SERVER_DEPS_AVAILABLE, "FastAPI test dependencies are not installed")
class NativeTranscriptionTest(unittest.TestCase):
    def test_only_active_cohere_alias_is_advertised_and_validated(self):
        model = "cohere-transcribe-2.0-nano"
        with (
            patch.object(api.Config, "model_type", model),
            patch.object(api.task_router, "recognizer_process_alive", return_value=True),
            patch.object(api, "decode_to_pcm", new=AsyncMock(side_effect=api.AudioTooLongError())) as decode,
            TestClient(api.create_app()) as http,
        ):
            models = [entry["id"] for entry in http.get("/v1/models").json()["data"]]
            self.assertEqual(models, ["whisper-1", "capswriter-crispasr", model])
            endpoint = "/v1/audio/transcriptions"
            schema = http.app.openapi()["paths"][endpoint]["post"]["requestBody"]["content"]
            self.assertEqual(schema["multipart/form-data"]["schema"]["properties"]["model"]["enum"], models)
            for fields in ({"model": "cohere-transcribe-2.0"}, {"model": model, "language": "ru"},
                           {"model": "whisper-1", "prompt": "ignored"},
                           {"model": "capswriter-crispasr", "temperature": "0.5"}):
                response = http.post(endpoint, data=fields, files={"file": ("a.wav", b"audio")})
                self.assertEqual(response.status_code, 400, response.text)
            decode.assert_not_awaited()
            http.post(endpoint, data={"model": model, "language": "zh-TW"}, files={"file": ("a.wav", b"audio")})
            decode.assert_awaited_once()
        self.assertEqual(api.TRANSCRIPTION_OPENAPI_EXTRA["requestBody"]["content"]["multipart/form-data"]
                         ["schema"]["properties"]["model"]["enum"], ["whisper-1"])

    def test_isolated_job_leaves_shared_route_available_and_rejects_second_native_job(self):
        started, release = threading.Event(), threading.Event()
        recognizer = api.NativeRecognizer()

        def wait_for_release(native, **_options):
            self.assertTrue(Path(native.wav_path).is_file())
            started.set()
            self.assertTrue(release.wait(5))
            return {"text": "long"}

        async def write_wav(_source, path, **_options):
            Path(path).write_bytes(b"wav")
            return 68.0

        futures = {}

        def register(task_id):
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            futures[task_id] = (loop, future)
            return future

        def submit(task_id, *_args, **_options):
            loop, future = futures[task_id]
            result = Result(task_id, "http:short", "file", is_final=True, text="short")
            loop.call_soon_threadsafe(future.set_result, result)

        router = SimpleNamespace(
            recognizer_process_alive=lambda: True, register=register,
            cancel=lambda task_id: futures.pop(task_id, None),
        )
        with patch.dict(os.environ, {"CAPSWRITER_CRISPASR_ISOLATE_LONG_FILES": "true"}), \
                patch.object(api, "NativeRecognizer", return_value=recognizer), \
                patch.object(recognizer, "_transcribe", side_effect=wait_for_release), \
                patch.object(api, "_native_model_available", return_value=True), \
                patch.object(api, "task_router", router), \
                patch.object(api, "decode_to_wav", side_effect=write_wav), \
                patch.object(api, "decode_to_pcm", new=AsyncMock(return_value=b"\0" * 6400)), \
                patch.object(api, "_split_and_submit", side_effect=submit), \
                TestClient(api.create_app()) as http, ThreadPoolExecutor() as executor:
            def post(model):
                return http.post("/v1/audio/transcriptions", data={"model": model}, files={"file": ("test.wav", b"audio")})

            native = executor.submit(post, "capswriter-crispasr")
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(post("capswriter-crispasr").status_code, 429)
                short = post("whisper-1")
                self.assertEqual(short.status_code, 200, short.text)
                self.assertEqual(short.json()["text"], "short")
                self.assertFalse(native.done())
            finally:
                release.set()
            self.assertEqual(native.result(timeout=5).json(), {"text": "long"})

    def test_diarized_upload_spools_a_single_stereo_file_and_cleans_up(self):
        from asyncio import get_running_loop

        fields = {
            "model": "capswriter-crispasr", "response_format": "diarized_json",
            "prompt": "專名", "temperature": "0.25",
        }
        pcm = bytes(68 * 16000 * 2 * 2)
        fixture = {"text": "第一段", "segments": [{"speaker": "B", "start": 0.0, "end": 1.0, "text": "第一段"}]}
        paths = []
        sources = []

        async def write_wav(source, path, *, timeout, max_audio_seconds, stereo):
            self.assertTrue(stereo)
            self.assertGreater(timeout, 0)
            self.assertGreaterEqual(max_audio_seconds, 68)
            self.assertEqual(source.read(), b"audio")
            sources.append(source)
            with wave.open(path, "wb") as output:
                output.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
                output.writeframes(pcm)
            return 68.0

        class Queue:
            def put(self, task, *, timeout):
                assert task.data == b""
                assert task.is_final
                assert task.native.response_format == "diarized_json"
                assert task.native.temperature == 0.25
                assert task.context == "專名"
                with wave.open(task.native.wav_path, "rb") as audio:
                    assert (audio.getnchannels(), audio.getsampwidth(), audio.getnframes()) == (2, 2, 68 * 16000)
                paths.append(Path(task.native.wav_path))
                result = Result(task.task_id, task.socket_id, "file", is_final=True, native_payload=fixture)
                self.loop.call_soon_threadsafe(self.future.set_result, result)

        task_queue = Queue()

        def register(_task_id):
            task_queue.loop = get_running_loop()
            task_queue.future = task_queue.loop.create_future()
            return task_queue.future

        router = SimpleNamespace(
            queue_in=task_queue, recognizer_process_alive=lambda: True, register=register,
            synthetic_socket_id=lambda ident: f"http:{ident}", socket_is_active=lambda _: True,
            cancel=lambda _: None,
        )
        with patch.object(api, "task_router", router), patch.object(api, "_native_model_available", return_value=True), \
                patch.object(api, "decode_to_pcm", new=AsyncMock()) as buffered_decode, \
                patch.object(api, "decode_to_wav", side_effect=write_wav):
            with TestClient(api.create_app()) as http:
                response = http.post("/v1/audio/transcriptions", data=fields, files={"file": ("meeting.wav", b"audio")})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), fixture)
                self.assertIn("capswriter-crispasr", [item["id"] for item in http.get("/v1/models").json()["data"]])
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].parent.exists())
        self.assertTrue(sources[0].closed)
        buffered_decode.assert_not_awaited()

    def test_invalid_speaker_audio_returns_400_before_queue_and_removes_spools(self):
        sources = []
        paths = []

        async def reject(source, path, **_options):
            sources.append(source)
            paths.append(Path(path))
            paths[-1].write_bytes(b"partial PCM")
            raise api.InvalidSpeakerAudioError("internal reason")

        with patch.object(api, "_native_model_available", return_value=True), \
                patch.object(api, "task_router", SimpleNamespace(recognizer_process_alive=lambda: True, register=Mock())) as router, \
                patch.object(api, "decode_to_wav", side_effect=reject):
            with TestClient(api.create_app()) as http:
                response = http.post(
                    "/v1/audio/transcriptions", data={"model": "capswriter-crispasr", "response_format": "diarized_json"},
                    files={"file": ("mono.wav", b"audio")},
                )
            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn("distinct stereo channels", response.json()["error"]["message"])
            router.register.assert_not_called()
        self.assertTrue(sources[0].closed)
        self.assertFalse(paths[0].parent.exists())

    def test_native_model_is_rejected_when_the_full_gguf_route_is_disabled(self):
        with patch.object(api, "_native_model_available", return_value=False), \
                patch.object(api.task_router, "recognizer_process_alive", return_value=True):
            with TestClient(api.create_app()) as http:
                response = http.post(
                    "/v1/audio/transcriptions", data={"model": "capswriter-crispasr"},
                    files={"file": ("meeting.wav", b"audio")},
                )
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("Unsupported model", response.json()["error"]["message"])
