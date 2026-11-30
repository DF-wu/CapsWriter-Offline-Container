from __future__ import annotations

import importlib.util
import queue
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("numpy", "rich", "websockets")),
    "server runtime dependencies are not installed",
)
class ServerPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        from core.server.engines.base import EngineCapabilities
        from core.server.state import WorkerState
        from core.server.worker.task_handler import TaskHandler

        self.output = queue.Queue()
        self.state = WorkerState()
        self.handler = TaskHandler(queue.Queue(), self.output, ["socket"], self.state)
        self.recognizer = Mock(capabilities=[EngineCapabilities.TIMESTAMPS])
        self.recognizer.create_stream.return_value = SimpleNamespace(
            accept_waveform=Mock(),
            result=SimpleNamespace(text="測試", tokens=["測試"], timestamps=[0.0]),
        )
        self.formatter = Mock(side_effect=lambda text: text + "。")
        self.handler.set_engine(self.recognizer)
        self.handler.pipeline.formatter.format = self.formatter

    def enqueue_and_dispatch(self, samples: int, *, offset: float, final: bool) -> None:
        from core.constants import AudioFormat
        from core.server.schema import Task

        self.handler.buffer.enqueue(Task(
            type="file",
            data=bytes(samples * AudioFormat.BYTES_PER_SAMPLE),
            offset=offset,
            overlap=0.0,
            task_id="task",
            socket_id="socket",
            is_final=final,
            time_start=1.0,
            time_submit=2.0 + offset,
            log_transcript=False,
        ))
        self.handler.dispatch_task(self.handler.buffer.pop())

    def test_empty_final_formats_prior_snapshot_and_syncs_tokens_once(self) -> None:
        from core.server.worker import pipeline

        with patch.object(pipeline, "sync_tokens_from_text", wraps=pipeline.sync_tokens_from_text) as sync:
            self.enqueue_and_dispatch(16000, offset=0.0, final=False)
            self.enqueue_and_dispatch(0, offset=1.0, final=True)

        partial = self.output.get_nowait()
        final = self.output.get_nowait()
        # The first result was still waiting to be read when the final ran.
        self.assertFalse(partial.is_final)
        self.assertEqual(partial.text, "測試")
        self.assertEqual(partial.tokens, ["測試"])
        self.assertEqual(partial.timestamps, [0.0])
        self.assertEqual(partial.time_submit, 2.0)
        self.assertTrue(final.is_final)
        self.assertEqual(final.text, "測試。")
        self.assertEqual(final.text_accu, "測試。")
        self.assertEqual(final.duration, 1.0)
        self.assertEqual(final.time_submit, 3.0)
        self.assertFalse(self.state.sessions)
        self.assertEqual(self.recognizer.decode_stream.call_count, 1)
        self.formatter.assert_called_once_with("測試")
        sync.assert_called_once_with(["測試"], [0.0], "測試。")

    def test_subminimum_final_pcm_counts_toward_duration_without_decoding(self) -> None:
        self.enqueue_and_dispatch(16000, offset=0.0, final=False)
        self.enqueue_and_dispatch(800, offset=1.0, final=True)

        self.assertAlmostEqual(self.output.get_nowait().duration, 1.0)
        final = self.output.get_nowait()
        self.assertAlmostEqual(final.duration, 1.05)
        self.assertTrue(final.is_final)
        self.assertEqual(final.text, "測試。")
        self.assertEqual(self.recognizer.decode_stream.call_count, 1)
