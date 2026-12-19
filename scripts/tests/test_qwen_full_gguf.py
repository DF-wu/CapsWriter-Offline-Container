"""Regression coverage for the full-audio Qwen3-ASR adapter."""
from __future__ import annotations

import io
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
import wave

@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required for audio tests")
class FullGGUFEngineTest(unittest.TestCase):
    def setUp(self):
        from core.server.engines import qwen_full_gguf as adapter

        self.adapter = adapter
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = tmp.name
        self.model = Path(root) / "example.gguf"
        self.runtime = Path(root) / "crispasr"
        self.model.touch()
        self.runtime.touch()
        self.process = Mock()
        self.process.poll.return_value = None
        popen = patch.object(adapter.subprocess, "Popen", return_value=self.process)
        self.popen = popen.start()
        self.addCleanup(popen.stop)
        self.request_patch = patch.object(adapter.CrispASREngine, "_request")
        self.request = self.request_patch.start()
        self.addCleanup(self.request_patch.stop)
        self.models = {"data": [{
            "id": str(self.model), "object": "model", "owned_by": "crispasr", "backend": "qwen3",
        }]}
        self.request.return_value = self.models

    def make_engine(self, **settings):
        engine = self.adapter.CrispASREngine(self.model, self.runtime, **settings)
        self.addCleanup(engine.cleanup)
        return engine

    def test_cohere_uses_iso_hints_and_native_times_only_for_files(self):
        import numpy as np

        self.models["data"][0]["backend"] = "cohere_v2"
        engine = self.make_engine(cohere=True, transcript_mode="clean", threads=6)
        self.assertIn(self.adapter.EngineCapabilities.TIMESTAMPS, engine.capabilities)
        self.assertIn("cohere_v2", self.popen.call_args.args[0])
        argv = self.popen.call_args.args[0]
        self.assertEqual(argv[argv.index("--transcript-mode") + 1], "clean")
        self.assertEqual(argv[argv.index("--threads") + 1], "6")
        stream = engine.create_stream()
        stream.accept_waveform(16000, np.zeros(16000, dtype=np.float32))
        self.request.return_value = {"text": "測試"}
        engine.decode_stream(stream, context="not a prompt", language="zh_TW", source="mic")
        form = self.request.call_args.kwargs["body"]
        self.assertIn(b'name="language"\r\n\r\nzh\r\n', form)
        self.assertNotIn(b"not a prompt", form)
        self.assertNotIn(b"verbose_json", form)
        self.request.return_value = {"text": "Hi, there!", "segments": [{"words": [
            {"word": "Hi,", "start": 0.1}, {"word": "there!", "start": 0.5},
        ]}]}
        engine.decode_stream(stream, language="english", source="file")
        form = self.request.call_args.kwargs["body"]
        self.assertIn(b'name="language"\r\n\r\nen\r\n', form)
        self.assertIn(b'name="timestamp_granularities[]"\r\n\r\nword', form)
        self.assertEqual(stream.result.tokens, ["Hi,", " there!"])
        self.assertEqual(stream.result.timestamps, [0.1, 0.5])
        with self.assertRaisesRegex(ValueError, "Cohere"):
            engine.decode_stream(stream, language="cantonese")

    def test_cohere_rejects_qwen_runtime_and_incomplete_alignments(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected Cohere"):
            self.make_engine(cohere=True)
        self.process.terminate.assert_called_once()
        for bad in (-1, 0.1, 2, float("nan"), True, "0.6"):
            payload = {"text": "a b", "segments": [{"words": [
                {"word": "a", "start": 0.2}, {"word": "b", "start": bad},
            ]}]}
            self.assertEqual(self.adapter.word_timings(payload, 1), ([], []))
        payload["segments"][0]["words"].pop()
        self.assertEqual(self.adapter.word_timings(payload, 1), ([], []))

    def test_cohere_file_keeps_unaligned_speech_between_native_word_times(self):
        from core.server.schema import Task
        from core.server.worker.pipeline import TaskPipeline
        from fork_server.http_api.openai_formatter import format_response

        self.models["data"][0]["backend"] = "cohere_v2"
        pipeline = TaskPipeline(self.make_engine(cohere=True))
        phrases = ["春天。", "Hello world!", "冬雪。"]
        for missing in range(3):
            with self.subTest(missing=missing):
                for index, phrase in enumerate(phrases):
                    response = {"text": phrase}
                    if index != missing:
                        response["segments"] = [{"words": [{"word": phrase, "start": 0.25}]}]
                    elif index == 1:
                        response["segments"] = [{"words": [{"word": "Hello", "start": 0.5}]}]
                    self.request.return_value = response
                    result = pipeline.process(Task(
                        task_id=str(missing), socket_id="test", type="file", data=bytes(64000),
                        offset=float(index), overlap=0, is_final=index == 2, time_start=0, time_submit=0,
                        log_transcript=False,
                    ))
                expected = "".join(phrases)
                self.assertEqual(result.text_accu, expected)
                self.assertEqual("".join(result.tokens), expected)
                self.assertEqual(len(result.tokens), len(result.timestamps))
                self.assertEqual(sorted(result.timestamps), result.timestamps)
                for index in range(3):
                    if index != missing:
                        self.assertIn(index + 0.25, result.timestamps)
                    else:
                        self.assertTrue(any(index <= t < index + 1 for t in result.timestamps))
                body, _ = format_response(result, "verbose_json", timestamp_granularities=["segment", "word"])
                self.assertEqual(body["text"], expected)
                for fmt in ("srt", "vtt"):
                    subtitles, _ = format_response(result, fmt)
                    for phrase in phrases:
                        self.assertIn(phrase, subtitles)

    def test_cohere_unaligned_tail_after_late_word_survives_time_overlap(self):
        from core.server.schema import Task
        from core.server.worker.pipeline import TaskPipeline

        self.models["data"][0]["backend"] = "cohere_v2"
        pipeline = TaskPipeline(self.make_engine(cohere=True))
        for tail, overlap, expected in (
            ("好", 0.5, "開始錄音好"),
            ("錄音結束", 0.5, "開始錄音結束"),
            ("錄音結束", 0.0, "開始錄音錄音結束"),
        ):
            with self.subTest(tail=tail, overlap=overlap):
                self.request.side_effect = [
                    {"text": "開始錄音", "segments": [{"words": [
                        {"word": "開始", "start": 0.1}, {"word": "錄音", "start": 1.25}]}]},
                    {"text": tail},
                ]
                for index in range(2):
                    result = pipeline.process(Task(
                        "file", bytes(96000), index * (1.5 - overlap), overlap, f"{tail}-{overlap}",
                        "peer", index == 1, 0, 0,
                        log_transcript=False,
                    ))
                self.assertEqual(result.text_accu, expected)
                self.assertEqual("".join(result.tokens), expected)
                self.assertEqual(result.timestamps[:2], [0.1, 1.25])
                self.assertEqual(result.timestamps, sorted(result.timestamps))

    def test_authenticates_expected_model_before_using_one_persistent_process(self):
        import numpy as np

        engine = self.make_engine(chunk_size=15, max_tokens=125)
        self.assertEqual(self.request.call_args.args[:2], ("GET", "/v1/models"))
        argv = self.popen.call_args.args[0]
        self.assertIn("--server", argv)
        self.assertIn("--no-gpu", argv)
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--lid-backend") + 1], "off")
        self.assertEqual(self.popen.call_args.kwargs["env"]["CRISPASR_API_KEYS"], engine._api_key)
        self.assertEqual(self.popen.call_args.kwargs["stderr"], subprocess.DEVNULL)
        self.assertEqual(self.popen.call_count, 1)

        stream = engine.create_stream()
        stream.accept_waveform(16_000, np.array([-1.0, 0.0, 0.5], dtype=np.float32))
        self.request.return_value = {"text": "測試結果"}
        engine.decode_stream(stream, context="中英聽寫", language="cantonese")
        self.assertEqual(self.request.call_args.args[:2], ("POST", "/v1/audio/transcriptions"))
        form = self.request.call_args.kwargs["body"]
        self.assertIn(b'name="language"\r\n\r\nCantonese\r\n', form)
        self.assertIn(b'name="context"\r\n\r\n' + "中英聽寫".encode(), form)
        self.assertIn(b'name="max_tokens"\r\n\r\n125\r\n', form)
        self.assertIn(b'name="chunk_seconds"\r\n\r\n15\r\n', form)
        with wave.open(io.BytesIO(form[form.index(b"RIFF"):])) as audio:
            self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()), (16000, 1, 2))
            self.assertEqual(audio.readframes(3), b"\x01\x80\x00\x00\xff\x3f")
        self.assertEqual(stream.result.text, "測試結果")
        self.assertEqual(stream.result.duration, 3 / 16_000)
        engine.decode_stream(stream)
        self.assertIn(b'name="language"\r\n\r\nauto\r\n', self.request.call_args.kwargs["body"])
        self.assertEqual(self.popen.call_count, 1)

    def test_failed_request_terminates_runtime_then_next_request_restarts(self):
        import numpy as np

        engine = self.make_engine()
        stream = engine.create_stream()
        stream.accept_waveform(16_000, np.array([0.0], dtype=np.float32))
        self.request.side_effect = [TimeoutError("internal details"), self.models, {"text": "recovered"}]
        with self.assertRaisesRegex(RuntimeError, "runtime timed out"):
            engine.decode_stream(stream)
        self.process.terminate.assert_called_once()
        engine.decode_stream(stream)
        self.assertEqual(stream.result.text, "recovered")
        self.assertEqual(self.popen.call_count, 2)

    def test_whole_file_responses_can_exceed_the_segment_limit_but_remain_bounded(self):
        from core.server.schema import NativeTranscription

        engine = self.make_engine()
        self.request_patch.stop()  # Exercise the real bounded reader after the model handshake.
        text = "字幕" * 180_000  # UTF-8 exceeds 1 MiB even though the character count does not.
        with patch.object(self.adapter.http.client, "HTTPConnection") as connect:
            response = connect.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            for fmt, body in (("srt", text), ("vtt", text), ("verbose_json", '{"text":"' + text + '"}')):
                with self.subTest(fmt=fmt):
                    response.read.side_effect = io.BytesIO(body.encode()).read
                    result = engine.transcribe_native(
                        NativeTranscription(str(self.model), fmt, None),
                        context="", language="auto", cancelled=lambda: False,
                    )
                    self.assertEqual(result if isinstance(result, str) else result["text"], text)

            response.read.side_effect = io.BytesIO(text.encode()).read
            with self.assertRaisesRegex(RuntimeError, "size limit"):
                engine._request("GET", "/v1/models", 1)
            response.read.assert_called_with(1024 * 1024 + 1)

            response.read.side_effect = lambda size: b"x" * size
            with self.assertRaisesRegex(RuntimeError, "size limit"):
                engine.transcribe_native(
                    NativeTranscription(str(self.model), "srt", None),
                    context="", language="auto", cancelled=lambda: False,
                )
            response.read.assert_called_with(self.adapter.MAX_NATIVE_RESPONSE_BYTES + 1)

    def test_cancelled_native_request_releases_the_resident_runtime(self):
        from core.server.schema import NativeTranscription

        engine = self.make_engine()
        cancelled = threading.Event()
        terminated = threading.Event()
        self.process.terminate.side_effect = terminated.set

        def stalled_request(*args, **kwargs):
            self.assertEqual(args[:2], ("POST", "/v1/audio/transcriptions"))
            body = b"".join(kwargs["body"])
            self.assertIn(b'name="diarize_method"\r\n\r\nenergy\r\n', body)
            self.assertEqual(kwargs["content_length"], len(body))
            cancelled.set()
            self.assertTrue(terminated.wait(2))
            raise OSError("closed")

        self.request.side_effect = stalled_request
        native = NativeTranscription(str(self.model), "diarized_json", None)
        with self.assertRaisesRegex(RuntimeError, "stopped before completion"):
            engine.transcribe_native(native, context="", language="auto", cancelled=cancelled.is_set)
        self.process.terminate.assert_called_once()
        self.assertIsNone(engine._process)

    def test_cuda_requires_native_gpu_init_and_keeps_mixed_language_auto(self):
        import numpy as np

        for suffix in (b"\n", b" (via registry 'CUDA')\n"):
            with self.subTest(suffix=suffix):
                self.process.stderr = io.BytesIO(
                    b"discovery log\ncrispasr_init_gpu_backend: using preferred GPU backend: CUDA0" + suffix
                )
                self.request.return_value = self.models
                with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/split-llama"}):
                    engine = self.make_engine(backend="cuda")
                argv = self.popen.call_args.args[0]
                self.assertNotIn("--no-gpu", argv)
                self.assertEqual(argv[argv.index("--gpu-backend") + 1], "cuda")
                self.assertEqual(argv[argv.index("--device") + 1], "0")
                self.assertEqual(argv[argv.index("--language") + 1], "auto")
                if self.adapter.sys.platform.startswith("linux"):
                    paths = self.popen.call_args.kwargs["env"]["LD_LIBRARY_PATH"].split(":")
                    self.assertEqual(paths[0], str(self.runtime.parent))
                    self.assertIn("/opt/capswriter/crisp-cuda/nvidia/cublas/lib", paths)
                    self.assertNotIn("/split-llama", paths)
                stream = engine.create_stream()
                stream.accept_waveform(16000, np.array([0.1], dtype=np.float32))
                self.request.return_value = {"text": "測試 CUDA"}
                engine.decode_stream(stream)
                self.assertIn(b'name="language"\r\n\r\nauto\r\n', self.request.call_args.kwargs["body"])
                self.assertEqual(stream.result.text, "測試 CUDA")
                engine.cleanup()

    def test_cuda_rejects_discovery_or_fallback_and_reaps_process(self):
        # Device discovery can succeed while the backend itself falls back to CPU.
        self.process.stderr = io.BytesIO(
            b"ggml_cuda_init: found 1 CUDA devices\nwarning: using preferred GPU backend: CUDA0\n"
        )
        with self.assertRaisesRegex(RuntimeError, "did not initialize CUDA0"):
            self.make_engine(backend="cuda", startup_timeout=0.3)
        self.process.terminate.assert_called_once()
        self.process.wait.assert_called_once()

    def test_unexpected_model_stops_process_before_transmitting_audio(self):
        self.request.return_value = {"data": [{"id": "different.gguf", "backend": "qwen3"}]}
        with self.assertRaisesRegex(RuntimeError, "unexpected Qwen3-ASR model"):
            self.make_engine()
        self.process.terminate.assert_called_once()
        self.request.assert_called_once()

    def test_native_cpu_releases_supervisor_before_retry(self):
        import numpy as np

        with patch.object(self.adapter.sys, "platform", "darwin"), patch.object(
            self.adapter.native_macos, "active", return_value=True,
        ):
            engine = self.make_engine()
            self.assertIn("native_macos_child.py", self.popen.call_args.args[0][3])
            self.assertEqual(self.popen.call_args.kwargs["stdin"], subprocess.PIPE)
            stream = engine.create_stream()
            stream.accept_waveform(16000, np.array([0.1], dtype=np.float32))
            self.request.side_effect = [TimeoutError(), self.models, {"text": "recovered"}]
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                engine.decode_stream(stream)
            self.process.stdin.close.assert_called_once()
            self.process.wait.assert_called_once_with(timeout=2)
            self.process.terminate.assert_not_called()
            engine.decode_stream(stream)
            self.assertEqual(stream.result.text, "recovered")
            self.assertEqual(self.popen.call_count, 2)

    def test_vulkan_masks_physical_device_and_enables_eager_attention(self):
        self.process.stderr = io.BytesIO(
            b"ggml_vulkan: 0 = AMD Radeon Pro 560X (MoltenVK) | supported\n"
            b"crispasr_init_gpu_backend: using preferred GPU backend: Vulkan0 (via registry 'Vulkan')\n"
        )
        with patch.object(self.adapter.sys, "platform", "darwin"), patch.dict(
            os.environ, {"CRISPASR_CORE_ATTN_EAGER_F32": "0", "CRISPASR_N_GPU_LAYERS": "0"}
        ):
            self.make_engine(backend="vulkan", vulkan_device=(2, "AMD Radeon Pro 560X"), vulkan_trace=True)
        argv = self.popen.call_args.args[0]
        self.assertEqual(argv[argv.index("--gpu-backend") + 1], "vulkan")
        self.assertEqual(argv[argv.index("--device") + 1], "0")
        env = self.popen.call_args.kwargs["env"]
        self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "2")
        self.assertEqual(env["CRISPASR_CORE_ATTN_EAGER_F32"], "1")
        self.assertEqual(env["GGML_SCHED_DEBUG"], "2")
        self.assertNotIn("CRISPASR_N_GPU_LAYERS", env)

    def test_vulkan_fails_closed_on_wrong_device_or_missing_initialization(self):
        selected = b"ggml_vulkan: 0 = AMD Radeon Pro 560 (MoltenVK) | supported\n"
        for marker in (
            selected,
            selected.replace(b"560", b"560X")
            + b"crispasr_init_gpu_backend: using preferred GPU backend: Vulkan0\n",
        ):
            with self.subTest(marker=marker), patch.object(self.adapter.sys, "platform", "darwin"):
                self.process.stderr = io.BytesIO(marker)
                with self.assertRaisesRegex(RuntimeError, "did not confirm Vulkan0"):
                    self.make_engine(
                        backend="vulkan", vulkan_device=(1, "AMD Radeon Pro 560"), startup_timeout=0.1,
                    )
                self.process.terminate.assert_called_once()
                self.process.reset_mock()

    def test_stream_validates_audio_and_cleanup_is_idempotent(self):
        import numpy as np

        engine = self.make_engine()
        stream = engine.create_stream()
        with self.assertRaisesRegex(ValueError, "16 kHz mono"):
            stream.accept_waveform(48_000, np.array([0.0], dtype=np.float32))
        engine.cleanup()
        engine.cleanup()
        self.process.terminate.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "runtime is closed"):
            engine.decode_stream(stream)


if __name__ == "__main__":
    unittest.main()
