"""Native long files share admission and the worker without entering the PCM queue."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
import wave

SERVER_DEPS_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("fastapi", "httpx", "multipart"))

if SERVER_DEPS_AVAILABLE:
    from fastapi.testclient import TestClient

    from core.server.schema import Result
    from fork_server.http_api import api


@unittest.skipUnless(SERVER_DEPS_AVAILABLE, "FastAPI test dependencies are not installed")
class NativeTranscriptionTest(unittest.TestCase):
    def test_diarized_upload_spools_a_single_stereo_file_and_cleans_up(self):
        from asyncio import get_running_loop

        fields = {
            "model": "capswriter-crispasr", "response_format": "diarized_json",
            "prompt": "專名", "temperature": "0.25",
        }
        pcm = bytes(68 * 16000 * 2 * 2)
        fixture = {"text": "第一段", "segments": [{"speaker": "B", "start": 0.0, "end": 1.0, "text": "第一段"}]}
        paths = []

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
                patch.object(api, "decode_to_pcm", new=AsyncMock(return_value=pcm)) as decode:
            with TestClient(api.create_app()) as http:
                response = http.post("/v1/audio/transcriptions", data=fields, files={"file": ("meeting.wav", b"audio")})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), fixture)
                self.assertIn("capswriter-crispasr", [item["id"] for item in http.get("/v1/models").json()["data"]])
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].parent.exists())
        self.assertEqual(decode.await_args.kwargs["channels"], 2)
        self.assertTrue(decode.await_args.kwargs["pcm16"])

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
