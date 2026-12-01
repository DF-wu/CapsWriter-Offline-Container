"""Model residency scenarios through the normal worker and recognition pipeline."""
import importlib.util
import queue
import sys
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch
from contextlib import ExitStack

from scripts.tests.test_task_handler import ActiveInference, ScriptedQueue


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("numpy", "rich", "websockets")),
    "server runtime dependencies are not installed",
)
class WorkerModelIdleTest(unittest.TestCase):
    def setUp(self):
        from core.server.engines.base import EngineCapabilities
        from core.server.engines.factory import EngineFactory
        from core.server.worker import task_handler

        self.now = 100.0
        self.output = queue.Queue()
        self.active = ActiveInference()
        self.created = []
        self.cleaned = []
        self.capabilities = [EngineCapabilities.PUNC, EngineCapabilities.TIMESTAMPS]
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.factory = patches.enter_context(
            patch.object(EngineFactory, "create_asr_engine", side_effect=self.create_engine)
        )
        patches.enter_context(patch.dict(sys.modules, sherpa_onnx=Mock()))
        clock = SimpleNamespace(monotonic=lambda: self.now, time=time.time)
        patches.enter_context(patch.object(task_handler, "time", clock))

    def create_engine(self, _model_type):
        generation = len(self.created) + 1
        engine = Mock(capabilities=self.capabilities)
        engine.cleanup.side_effect = lambda: self.cleaned.append(generation)
        engine.create_stream.return_value = SimpleNamespace(
            accept_waveform=Mock(),
            result=SimpleNamespace(text="GPU", tokens=["GPU"], timestamps=[0.0]),
        )
        self.created.append(weakref.ref(engine))
        return engine

    def start_worker(self, **options):
        from core.server.worker import RecognizerWorker

        worker = RecognizerWorker(
            ScriptedQueue(), self.output, ["socket"], active_inference=self.active, **options,
        )
        with patch.object(worker, "_setup_environment"):
            worker.initialize()
        self.assertIs(self.output.get_nowait(), True)
        return worker

    def task(self, task_id="stream", **options):
        from core.server.schema import Task

        return Task(
            task_id=task_id, socket_id="socket", type="mic", data=bytes(16000 * 4),
            offset=0, overlap=0, time_start=1, time_submit=2, **options,
        )

    def test_default_keeps_initial_model_resident(self):
        worker = self.start_worker()
        self.now += 1_000_000
        worker.handler.drain_queue()
        worker.handler.dispatch_task(self.task(is_final=True))
        self.assertEqual(self.output.get_nowait().text, "GPU")
        self.assertEqual(self.factory.call_count, 1)
        self.assertEqual(self.cleaned, [])

    def test_idle_threshold_from_completion_and_wake_between_segments(self):
        worker = self.start_worker(model_idle_unload_seconds=5)
        self.now += 4
        worker.handler.dispatch_task(self.task(is_final=False))
        partial = self.output.get_nowait()
        self.assertEqual(partial.text, "GPU")
        self.now += 4
        worker.handler.drain_queue()
        self.assertEqual(self.cleaned, [])
        self.now += 1
        worker.handler.drain_queue()
        worker.handler.drain_queue()
        self.assertIsNone(self.created[0]())
        self.assertEqual(self.cleaned, [1])

        command = self.task("command", is_final=True)
        command.type, command.command = "cmd", "gpu_boost"
        worker.handler.dispatch_task(command)
        self.assertEqual(self.factory.call_count, 1)
        final = self.task(is_final=True)
        final.data = b""
        worker.handler.queue_in.put(final)
        worker.handler.queue_in.put(self.task("another", is_final=True))
        worker.handler.drain_queue()
        while not worker.handler.buffer.is_empty:
            worker.handler.dispatch_task(worker.handler.buffer.pop())
        self.assertEqual([self.output.get_nowait().text for _ in range(2)], ["GPU", "GPU"])
        self.assertNotIn(("socket", "stream"), worker.state.sessions)
        self.assertEqual(self.factory.call_count, 2)
        self.assertTrue(self.output.empty())

        self.now += 5
        worker.handler.drain_queue()
        worker._is_running = True
        worker.stop()
        self.assertEqual(self.cleaned, [1, 2])

    def test_expiry_and_disconnect_during_load_skip_decode_and_clear_lease(self):
        from core.server.engines.factory import EngineFactory

        for expired in (False, True):
            with self.subTest(expired=expired):
                worker = self.start_worker(model_idle_unload_seconds=1)
                self.now += 1
                worker.handler.drain_queue()
                task = self.task(is_final=True, deadline_monotonic=self.now + 3)
                worker.handler.buffer.enqueue(task)

                def load(model_type):
                    self.assertEqual(self.active.values, [self.now, task.deadline_monotonic])
                    if expired:
                        self.now += 3
                    else:
                        worker.handler.sockets_id.clear()
                    return self.create_engine(model_type)

                with patch.object(EngineFactory, "create_asr_engine", side_effect=load):
                    worker.handler.dispatch_task(worker.handler.buffer.pop())
                self.created[-1]().create_stream.assert_not_called()
                self.assertEqual(worker.state.sessions, {})
                self.assertEqual(self.active.values, [0.0, 0.0])
                self.assertTrue(self.output.empty())

    def test_partial_reload_failure_is_scoped_and_next_audio_retries(self):
        from core.server.engines.base import EngineCapabilities
        from core.server.engines.factory import EngineFactory

        worker = self.start_worker(model_idle_unload_seconds=1)
        self.now += 1
        worker.handler.drain_queue()
        for task_id in ("failed", "next"):
            worker.handler.buffer.enqueue(self.task(task_id, is_final=True))
        with self.assertLogs("server", "ERROR"), patch.object(
            EngineFactory, "create_punc_engine", side_effect=RuntimeError("private"),
        ):
            self.capabilities = [EngineCapabilities.TIMESTAMPS]
            worker.handler.dispatch_task(worker.handler.buffer.pop())
        failure = self.output.get_nowait()
        self.assertTrue(failure.is_final)
        self.assertEqual(failure.error_code, "worker_processing_failed")
        self.assertNotIn("private", failure.error_message)
        self.assertEqual(self.cleaned, [1, 2])
        self.assertEqual(self.active.values, [0.0, 0.0])
        self.assertEqual(set(worker.state.sessions), {("socket", "next")})

        self.capabilities.append(EngineCapabilities.PUNC)
        worker.handler.dispatch_task(worker.handler.buffer.pop())
        self.assertEqual(self.output.get_nowait().text, "GPU")
        self.assertEqual(self.factory.call_count, 3)

    def test_model_cleanup_releases_every_component_after_a_cleanup_failure(self):
        from core.server.worker.model_loader import ModelLoader

        loader = ModelLoader()
        recognizer, punc, aligner = Mock(), Mock(), Mock()
        recognizer.cleanup.side_effect = RuntimeError("native cleanup failed")
        loader.recognizer, loader.punc_model, loader.aligner = recognizer, punc, aligner
        with self.assertLogs("server", "ERROR"):
            loader.cleanup()
        loader.cleanup()
        for component in (recognizer, punc, aligner):
            component.cleanup.assert_called_once_with()
        self.assertEqual((loader.recognizer, loader.punc_model, loader.aligner), (None,) * 3)
