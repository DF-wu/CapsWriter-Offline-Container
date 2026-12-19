import importlib.util
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("fastapi", "numpy", "uvicorn", "rich", "colorama")),
    "inference service dependencies are required",
)
class InferenceServiceTests(unittest.TestCase):
    def test_stalled_native_operation_terminates_inferencer(self):
        # A real timeout exits the interpreter, so isolate it from the runner.
        program = textwrap.dedent("""
            import time
            from types import SimpleNamespace
            from fastapi.testclient import TestClient
            from fork_server.inference_service import create_app

            def stall(text):
                print("entered", flush=True)
                time.sleep(30)

            loader = SimpleNamespace(punc_model=SimpleNamespace(punctuate=stall))
            app = create_app(loader, "test-key", operation_timeout=0.2)
            with TestClient(app) as client:
                client.post("/internal/v1/punctuate", json={"text": "test"},
                            headers={"Authorization": "Bearer test-key"})
        """)
        result = subprocess.run([sys.executable, "-c", program], timeout=15, capture_output=True)
        self.assertIn(b"entered", result.stdout, result.stderr)
        self.assertIn(b"Timeout", result.stderr)
        self.assertEqual(result.returncode, 1)

    def test_pipeline_uses_remote_models_and_can_switch_backend(self):
        import numpy as np
        import uvicorn
        from core.server.engines.base import RecognitionResult
        from core.server.privacy import transcript_logging_enabled
        from core.server.schema import Task
        from core.server.worker.model_loader import ModelLoader
        from core.server.worker.pipeline import TaskPipeline

        class Model:
            capabilities = []

            def create_stream(self):
                return SimpleNamespace(accept_waveform=self.accept, result=RecognitionResult())

            def accept(self, rate, audio):
                self.first_sample = float(audio[0])
                self.rate = rate

            def decode_stream(self, stream, *, context, language, source):
                stream.result.text = f"{self.name} {context} {language} {self.rate} {self.first_sample:g}"
                if transcript_logging_enabled():
                    raise AssertionError("remote decode must honor transcript privacy")

        model = Model()
        model.name = "first"
        loader = SimpleNamespace(
            recognizer=model,
            punc_model=SimpleNamespace(punctuate=lambda text: text + "。"),
            aligner=SimpleNamespace(align=lambda **kwargs: SimpleNamespace(
                items=[SimpleNamespace(text="first", start_time=0.125)],
            )),
        )

        with socket.socket() as listener, patch.dict(os.environ, {"CAPSWRITER_INFERENCE_KEY": "test-key"}):
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            with patch.dict(os.environ, {"CAPSWRITER_INFERENCE_URL": f"http://127.0.0.1:{port}"}):
                gateway = ModelLoader()
                gateway.load()
                self.addCleanup(gateway.cleanup)
                pipeline = TaskPipeline(gateway.recognizer, gateway.punc_model, gateway.aligner)
                audio = np.full(4000, 0.5, dtype=np.float32).tobytes()

                def transcribe(task_id):
                    return pipeline.process(Task(
                        "file", audio, 0.0, 0.0, task_id, "peer", True, 0, 0,
                        context="台灣", language="zh", log_transcript=False,
                    ))

                self.assertFalse(gateway.recognizer.ready())
                from fork_server.inference_service import create_app

                def use_backend(name):
                    model.name = name
                    server = uvicorn.Server(uvicorn.Config(
                        create_app(loader, "test-key"), log_level="error", lifespan="off",
                    ))
                    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener.dup()]})
                    thread.start()
                    return server, thread

                for name in ("first", "second"):
                    server, thread = use_backend(name)
                    try:
                        deadline = time.monotonic() + 5
                        while not server.started and thread.is_alive() and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertTrue(gateway.recognizer.ready())
                        result = transcribe(name)
                        self.assertEqual(result.text, f"{name} 台灣 zh 16000 0.5。")
                        self.assertEqual(result.timestamps[0], 0.125)
                    finally:
                        server.should_exit = True
                        thread.join(5)
                    self.assertFalse(thread.is_alive())
                    self.assertFalse(gateway.recognizer.ready())

    def test_remote_cohere_keeps_unaligned_prefix_across_silence(self):
        from config_server import ServerConfig
        from core.server.schema import Task
        from core.server.worker.pipeline import TaskPipeline
        from fork_server.inference_client import InferenceClient

        with patch.dict(os.environ, {"CAPSWRITER_INFERENCE_KEY": "test-key"}):
            client = InferenceClient("http://127.0.0.1:6018")
        payloads = [
            {"text": "早安", "tokens": [], "timestamps": []},
            {"text": "", "tokens": [], "timestamps": []},
            {"text": "台北", "tokens": ["台北"], "timestamps": [0.1]},
        ]
        with (patch.object(ServerConfig, "model_type", "cohere-transcribe-2.0"),
              patch.object(client, "_request", side_effect=payloads)):
            pipeline = TaskPipeline(client)
            for index in range(3):
                result = pipeline.process(Task(
                    "file", bytes(64000), index * 0.5, 0.5, "split", "peer", index == 2, 0, 0,
                    log_transcript=False,
                ))
        self.assertEqual(result.text_accu, "早安台北")
        self.assertEqual(result.tokens, ["早", "安", "台北"])
        self.assertEqual(result.timestamps, [0.0, 0.5, 1.1])

    def test_internal_routes_reject_wrong_token_and_malformed_audio(self):
        from fastapi.testclient import TestClient
        from fork_server.inference_service import create_app

        client = TestClient(create_app(SimpleNamespace(), "test-key"))
        route = "/internal/v1/recognize"
        self.assertEqual(client.post(route, json={}).status_code, 401)
        response = client.post(route, content=json.dumps({"pcm": "invalid!"}), headers={
            "Authorization": "Bearer test-key",
        })
        self.assertEqual(response.status_code, 400)
