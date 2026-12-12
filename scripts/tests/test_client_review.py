"""Client entrypoint and output regressions reported during PR review."""
from __future__ import annotations

import ast
import asyncio
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from fork_client.transcripts import TranscriptHistory
from scripts.tests.test_upstream_refresh import load_definitions


class ClientReviewTests(unittest.TestCase):
    def test_requested_files_select_file_mode_without_dropping_missing_paths(self):
        for include_valid in (False, True):
            with self.subTest(include_valid=include_valid), tempfile.TemporaryDirectory() as tmp:
                missing = Path(tmp) / "missing.wav"
                valid = Path(tmp) / "present.wav"
                valid.write_bytes(b"audio fixture")
                requested = [valid, missing] if include_valid else [missing]
                dispatched = []

                class FileRunner:
                    def __init__(self, app, files):
                        self.files = files

                    async def run(self):
                        dispatched.extend(self.files)

                def mic_runner(app):
                    self.fail("Explicit file arguments must not start microphone mode")

                client_type = load_definitions(
                    "core/client/app.py", {"CapsWriterClient"},
                    Path=Path, os=os, sys=sys, register_signal=lambda *_: None,
                    FileRunner=FileRunner, MicRunner=mic_runner,
                    asyncio=asyncio, logger=logging.getLogger(__name__),
                    console=SimpleNamespace(print=lambda *_: None),
                )["CapsWriterClient"]
                client = object.__new__(client_type)
                client.loop = asyncio.new_event_loop()
                client._stop_requested = threading.Event()
                client.stop = client._stop_requested.set
                try:
                    with patch.object(sys, "argv", ["start_client.py", *map(str, requested)]):
                        client.start()
                finally:
                    client.loop.close()
                self.assertEqual(dispatched, requested)

    def test_missing_media_reports_error_before_connecting(self):
        transcriber = load_definitions(
            "core/client/transcribe/file_transcriber.py", {"FileTranscriber"},
            logger=logging.getLogger("missing-media-review"),
        )["FileTranscriber"]
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.wav"
            instance = transcriber(SimpleNamespace(), missing)
            with self.assertLogs("missing-media-review", level="ERROR") as logs:
                self.assertFalse(asyncio.run(instance.check()))
            self.assertIn(str(missing), logs.output[0])

    async def _run_result_case(
        self, *, process_name="Code.exe", text="hello", focus_before=False,
        focus_after=False, cancel_enter=False, llm=False, delivery_fails=False,
        capture_window=(1, 10), operating_system="Windows", correction_fails=False,
        hot=False, hot_rule=True, phoneme_text=None, rule_substitute=str, error_code=None,
    ):
        events = []
        focus = (1, 10)
        output_started = asyncio.Event()
        allow_output = asyncio.Event()
        if focus_before:
            focus = (2, 10)

        def type_text(value):
            events.append(("type", value))

        def get_focus():
            return focus

        output_namespace = load_definitions(
            "core/client/output/text_output.py",
            {"TextOutput", "OutputTarget", "target_output", "allows_target_input"},
            contextmanager=contextmanager,
            _output_target=ContextVar("test_output_target", default=None),
            get_foreground_window_identity=get_focus,
            keyboard=SimpleNamespace(write=type_text),
            _get_pynput_keyboard=lambda: SimpleNamespace(
                Controller=lambda: SimpleNamespace(type=type_text),
            ),
            platform=SimpleNamespace(system=lambda: operating_system),
            logger=logging.getLogger(__name__),
        )
        config = SimpleNamespace(
            traditional_convert=False, hot=hot, hot_rule=hot_rule, paste=False,
            paste_apps=["CODE.EXE"], enter_apps=[("code.exe", 0)],
            llm_enabled=llm, save_audio=False, trash_punc=False,
        )
        output_namespace["Config"] = config
        text_output = output_namespace["TextOutput"]

        async def output(value, *, paste):
            events.append(("paste-mode", paste))
            if delivery_fails:
                raise RuntimeError("native delivery failed")
            text_output._type_text(value)

        async def llm_output(value, *, paste, matched_hotwords):
            self.assertEqual(matched_hotwords, correction.similars)
            self.assertEqual(state.last_output_text, "previous output")
            self.assertEqual(state.transcripts.snapshot()[0].result, value)
            output_started.set()
            await allow_output.wait()
            await asyncio.to_thread(text_output._type_text, value.upper())
            state.set_output_text(value.upper())
            return SimpleNamespace(result=value.upper(), processed=False)

        def print_console(value, *, markup=True, **_kwargs):
            if "[/malformed]" in value:
                self.assertFalse(markup)

        console = SimpleNamespace(print=print_console, line=lambda: None)
        def save(value):
            state.last_output_text = value
            events.append(("save", value))

        state = SimpleNamespace(
            last_output_text="previous output",
            last_recognition_text="previous recognition",
            transcripts=TranscriptHistory(),
            set_output_text=save,
            pop_output_target=lambda _task_id: capture_window,
        )
        correction = SimpleNamespace(text=phoneme_text or text, matches=[], similars=[("a", "b", 1)])
        def correct(*_args, **_kwargs):
            self.assertTrue(hot or llm, "unused phoneme lookup")
            if correction_fails:
                raise RuntimeError("phoneme correction failed")
            return correction

        hotword = SimpleNamespace(
            get_phoneme_corrector=lambda: SimpleNamespace(correct=correct),
            get_rule_corrector=lambda: SimpleNamespace(substitute=rule_substitute),
        )
        processor_type = load_definitions(
            "core/client/output/result_processor.py", {"ResultProcessor"},
            asyncio=asyncio, time=time, Config=config, console=console, deque=deque,
            logger=logging.getLogger(__name__),
            TextOutput=text_output, OutputTarget=output_namespace["OutputTarget"],
            target_output=output_namespace["target_output"],
            get_active_window_info=lambda: {"process_name": process_name},
            get_foreground_window_identity=get_focus,
            keyboard=SimpleNamespace(press_and_release=lambda value: events.append(("key", value))),
            broadcast_output_udp=lambda *_: None,
        )["ResultProcessor"]
        helper_path = Path(__file__).resolve().parents[2] / "core/client/output/result_processor.py"
        helper = next(
            node for node in ast.parse(helper_path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "_auto_enter"
        )
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(helper_path), "exec"),
             processor_type._handle_message.__globals__)
        processor = processor_type(SimpleNamespace(
            state=state, hotword=hotword, output=SimpleNamespace(output=output),
            llm=SimpleNamespace(process_and_output=llm_output),
        ))
        result = SimpleNamespace(
            task_id="task", text=text, time_complete=2, time_submit=1, is_final=True,
            error_code=error_code,
        )
        if error_code:
            targets = {"task": capture_window}
            recordings = {"task": Path("recording.wav")}
            state.pop_output_target = targets.pop
            state.pop_audio_file = recordings.pop
            state.transcripts.update_preview("task", "partial")
            await processor._handle_message(result)
            self.assertFalse(targets)
            self.assertFalse(recordings)
            self.assertEqual(state.transcripts.preview(), "")
            config.mic_live_preview = True
            result.error_code = None
            result.text = "late fragment"
            for is_final in (False, True):
                result.is_final = is_final
                await processor._handle_message(result)
                self.assertEqual(state.transcripts.preview(), "")
            self.assertEqual(state.last_recognition_text, "previous recognition")
        elif llm and not focus_before and text.strip():
            task = asyncio.create_task(processor._handle_message(result))
            await asyncio.wait_for(output_started.wait(), 1)
            self.assertIsNone(processor._auto_enter_task)
            if focus_after:
                focus = (2, 10)
            allow_output.set()
            await task
        elif correction_fails:
            with self.assertRaisesRegex(RuntimeError, "phoneme correction failed"):
                await processor._handle_message(result)
        else:
            await processor._handle_message(result)
        delayed_enter = processor._auto_enter_task
        if focus_after:
            focus = (2, 10)
        if cancel_enter:
            processor._cancel_auto_enter()
        if delayed_enter is not None:
            await asyncio.gather(delayed_enter, return_exceptions=True)
        self.entries = state.transcripts.snapshot()
        return events

    def test_auto_enter_occurs_after_matching_app_output(self):
        self.assertEqual(asyncio.run(self._run_result_case()), [
            ("paste-mode", True), ("type", "hello"), ("save", "hello"), ("key", "enter"),
        ])
        self.assertEqual(self.entries[0].status, "已傳送輸入指令")
        self.assertEqual(asyncio.run(self._run_result_case(process_name="other.exe")), [
            ("paste-mode", False), ("type", "hello"), ("save", "hello"),
        ])

    def test_auto_enter_tracks_focus_and_can_be_cancelled(self):
        for changes in ({"focus_after": True}, {"cancel_enter": True}):
            with self.subTest(changes=changes):
                events = asyncio.run(self._run_result_case(**changes))
                self.assertIn(("type", "hello"), events)
                self.assertNotIn(("key", "enter"), events)

    def test_focus_change_preserves_result_without_injection(self):
        events = asyncio.run(self._run_result_case(focus_before=True))
        self.assertEqual(self.entries[0].result, "hello")
        self.assertEqual(self.entries[0].status, "無法確認原目標視窗")
        self.assertNotIn(("type", "hello"), events)
        self.assertNotIn(("key", "enter"), events)

    def test_async_llm_waits_for_output_and_checks_focus_in_worker(self):
        self.assertEqual(asyncio.run(self._run_result_case(llm=True)), [
            ("type", "HELLO"), ("save", "HELLO"), ("key", "enter"),
        ])
        self.assertEqual(asyncio.run(self._run_result_case(llm=True, focus_after=True)), [
            ("save", "HELLO"),
        ])
        self.assertEqual(self.entries[0].original, "hello")
        self.assertEqual(self.entries[0].result, "HELLO")
        self.assertEqual(self.entries[0].status, "無法確認原目標視窗")

    def test_delivery_failure_keeps_result_and_skips_enter(self):
        with self.assertLogs(level="WARNING"):
            self.assertEqual(asyncio.run(self._run_result_case(delivery_fails=True)), [
                ("paste-mode", True),
            ])
        self.assertEqual(self.entries[0].result, "hello")
        self.assertEqual(self.entries[0].status, "自動輸入失敗")

    def test_unknown_windows_target_keeps_result_without_injection(self):
        events = asyncio.run(self._run_result_case(capture_window=None))
        self.assertEqual(events, [("paste-mode", True)])
        self.assertEqual(self.entries[0].status, "無法確認原目標視窗")
        events = asyncio.run(self._run_result_case(capture_window=None, operating_system="Linux"))
        self.assertIn(("key", "enter"), events)

    def test_result_recovery_precedes_correction_and_markup_is_literal(self):
        events = asyncio.run(self._run_result_case(correction_fails=True, hot=True))
        self.assertEqual(events, [])
        self.assertEqual(self.entries[0].original, "hello")
        self.assertEqual(self.entries[0].result, "hello")
        events = asyncio.run(self._run_result_case(text="hello [/malformed]"))
        self.assertIn(("type", "hello [/malformed]"), events)
        self.assertIn(("key", "enter"), events)

    def test_empty_result_does_not_type_or_send_enter(self):
        self.assertEqual(asyncio.run(self._run_result_case(text=" ")), [])
        self.assertFalse(self.entries)

    def test_stream_failure_is_not_a_final_transcript_even_if_more_audio_arrives(self):
        for code, text, reason in (
            ("websocket_task_audio_limit_exceeded", "", "時長"),
            ("worker_processing_failed", "incomplete text", "辨識失敗"),
        ):
            with self.subTest(code=code):
                with self.assertLogs(__name__, level="WARNING") as logs:
                    self.assertEqual(asyncio.run(self._run_result_case(
                        error_code=code, text=text, hot=True,
                    )), [])
                self.assertFalse(self.entries)
                self.assertIn(reason, logs.output[0])

    def test_microphone_hotwords_and_rules_can_be_toggled_independently(self):
        for hot, hot_rule, expected in (
            (False, False, "派森版本一"),
            (False, True, "派森v1"),
            (True, False, "Python版本一"),
            (True, True, "Pythonv1"),
        ):
            with self.subTest(hot=hot, hot_rule=hot_rule):
                events = asyncio.run(self._run_result_case(
                    text="派森版本一", phoneme_text="Python版本一", hot=hot, hot_rule=hot_rule,
                    rule_substitute=lambda value: value.replace("版本一", "v1"),
                ))
                self.assertIn(("type", expected), events)
                self.assertEqual(self.entries[0].original, "派森版本一")
                self.assertEqual(self.entries[0].result, expected)


class ClientClipboardTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "core/client/clipboard/clipboard.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions = [
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {
                "_open_windows_clipboard", "_replace_windows_text", "_restore_windows_text", "paste_text",
            }
        ]
        self.tapped = []
        self.fail_injection = False
        self.original = "先前複製的內容"
        self.content = self.original
        self.sequence = 42
        self.formats = [13]
        self.is_open = False

        def tap(key):
            self.tapped.append(key)
            if self.fail_injection:
                raise RuntimeError("keyboard rejected paste")

        keyboard = SimpleNamespace(
            Controller=lambda: SimpleNamespace(pressed=lambda _: nullcontext(), tap=tap),
            Key=SimpleNamespace(ctrl="ctrl", cmd="cmd"),
        )
        self.pasted = asyncio.Event()
        self.release_delay = asyncio.Event()

        async def delay(_seconds):
            self.pasted.set()
            await self.release_delay.wait()

        self.platform = SimpleNamespace(system=lambda: "Windows")
        self.writes = []
        self.pyclip = SimpleNamespace(paste=lambda **_: self.content, copy=self.copy_external)
        namespace = {
            "Callable": Callable,
            "contextmanager": contextmanager,
            "platform": self.platform,
            "asyncio": SimpleNamespace(sleep=delay),
            "pyclip": self.pyclip,
            "_get_pynput_keyboard": lambda: keyboard,
            "logger": logging.getLogger(__name__),
        }
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
        self.paste_text = namespace["paste_text"]

        def open_clipboard(owner):
            self.assertEqual(owner, 101)
            self.assertFalse(self.is_open)
            self.is_open = True

        def close_clipboard():
            self.assertTrue(self.is_open)
            self.is_open = False

        def add_text(text, clipboard_format):
            self.assertTrue(self.is_open)
            self.assertEqual(clipboard_format, 13)
            self.content = text
            self.formats = [13]
            self.sequence += 1
            self.writes.append(text)

        def empty_clipboard():
            self.assertTrue(self.is_open)
            self.content = ""
            self.formats.clear()
            self.sequence += 1

        def next_format(clipboard_format):
            self.assertTrue(self.is_open)
            remaining = self.formats if not clipboard_format else self.formats[self.formats.index(clipboard_format) + 1:]
            return remaining[0] if remaining else 0

        clipboard = ModuleType("win32clipboard")
        clipboard.OpenClipboard = open_clipboard
        clipboard.CloseClipboard = close_clipboard
        clipboard.EnumClipboardFormats = next_format
        clipboard.GetClipboardData = lambda _: self.content
        clipboard.EmptyClipboard = empty_clipboard
        clipboard.SetClipboardText = add_text
        clipboard.GetClipboardSequenceNumber = lambda: self.sequence
        constants = SimpleNamespace(CF_TEXT=1, CF_OEMTEXT=7, CF_UNICODETEXT=13, CF_LOCALE=16)
        def create_window(*args):
            self.assertEqual(args[8], -3)
            return 101

        def destroy_window(hwnd):
            self.assertEqual(hwnd, 101)
            self.assertFalse(self.is_open)

        windows = SimpleNamespace(CreateWindowEx=create_window, DestroyWindow=destroy_window)
        modules = patch.dict(sys.modules, {
            "win32clipboard": clipboard, "win32con": constants, "win32gui": windows,
        })
        modules.start()
        self.addCleanup(modules.stop)

    def copy_external(self, value):
        self.assertFalse(self.is_open)
        self.content = value
        self.sequence += 1

    async def begin_paste(self):
        task = asyncio.create_task(self.paste_text("辨識結果"))
        await asyncio.wait_for(self.pasted.wait(), 1)
        self.assertEqual(self.tapped, ["v"])
        return task

    async def test_restores_text_and_preserves_same_text_copied_externally(self):
        task = await self.begin_paste()
        self.release_delay.set()
        self.assertTrue(await task)
        self.assertEqual(self.content, self.original)

        self.writes.clear()
        self.tapped.clear()
        self.pasted.clear()
        self.release_delay.clear()
        task = await self.begin_paste()
        self.copy_external("辨識結果")
        self.release_delay.set()
        self.assertTrue(await task)
        self.assertEqual(self.content, "辨識結果")
        self.assertEqual(self.writes, ["辨識結果"])

    async def test_rich_clipboard_remains_available_for_manual_paste(self):
        self.formats = [13, 99]
        self.assertFalse(await self.paste_text("辨識結果"))
        self.assertEqual(self.content, self.original)
        self.assertEqual(self.formats, [13, 99])
        self.assertEqual(self.tapped, [])

    async def test_injection_failure_or_cancellation_restores_clipboard(self):
        self.fail_injection = True
        with self.assertRaisesRegex(RuntimeError, "keyboard rejected paste"):
            await self.paste_text("辨識結果")
        self.assertEqual(self.content, self.original)

        self.fail_injection = False
        self.tapped.clear()
        task = await self.begin_paste()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.content, self.original)

    async def test_focus_change_during_paste_restores_clipboard_without_injection(self):
        states = iter((True, False))
        self.assertFalse(await self.paste_text("辨識結果", allow_paste=lambda: next(states)))
        self.assertEqual(self.content, self.original)
        self.assertEqual(self.tapped, [])

    async def test_portable_clearance_preserves_different_external_text(self):
        self.platform.system = lambda: "Linux"
        task = await self.begin_paste()
        self.copy_external("新內容")
        self.release_delay.set()
        self.assertTrue(await task)
        self.assertEqual(self.content, "新內容")


if __name__ == "__main__":
    unittest.main()
