"""Settings and startup checks without audio devices, model imports or hooks."""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from config_client import ClientConfig
from fork_client.practice import DiagnosticError, microphone_sample, replay_sample, transcribe_sample
from fork_client.shortcut_keys import normalize_shortcut
from fork_client.settings import (
    SettingsError, apply_overrides, effective_settings, load_overrides,
    probe_connection, save_overrides, save_profile_changes, validate, websocket_url,
)
import start_client


class ClientSettingsTest(unittest.TestCase):
    def test_multiline_prompt_round_trips_and_language_matches_the_wire_limit(self):
        prompt = "CapsWriter\r\nMusci\t中文"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "client-settings.json"
            save_overrides({"context": prompt, "language": "a" * 32}, path)
            with self.assertRaisesRegex(SettingsError, "32"):
                save_profile_changes({"language": "a" * 33}, path)
            self.assertEqual(load_overrides(path), {"context": prompt, "language": "a" * 32})

    def test_segment_limits_apply_to_the_combined_saved_profile(self):
        for field, value in (("mic_seg_duration", 120), ("file_seg_duration", 0.5), ("mic_seg_overlap", 9)):
            with self.subTest(field=field), self.assertRaises(SettingsError):
                validate({field: value})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "client-settings.json"
            save_overrides({"mic_seg_duration": 61, "mic_seg_overlap": 3}, path)
            with self.assertRaisesRegex(SettingsError, "合計不得超過 64 秒"):
                save_profile_changes({"mic_seg_overlap": 4}, path)
            self.assertEqual(load_overrides(path)["mic_seg_overlap"], 3)
            with self.assertRaisesRegex(SettingsError, "對齊"):
                save_profile_changes({"file_seg_duration": 1.00002, "file_seg_overlap": 0}, path)

    def test_portable_profile_preserves_keys_only_for_matching_role_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "client-settings.json"
            role = {"provider": "openai", "api_url": "https://example.test/v1", "model": "previous", "api_key": "fixture"}
            save_overrides({"input_device": "Desk mic", "roles": {name: role for name in ("same", "moved", "cleared")}}, path)
            imported = {
                "same": {"provider": "openai", "api_url": role["api_url"], "model": "new"},
                "moved": {"provider": "openai", "api_url": "https://replacement.test/v1"},
                "cleared": {"provider": "openai", "api_url": role["api_url"], "api_key": ""},
            }
            save_profile_changes({"roles": imported}, path)
            saved = load_overrides(path)
            self.assertEqual(saved["input_device"], "Desk mic")
            self.assertEqual(saved["roles"]["same"]["api_key"], "fixture")
            self.assertEqual(saved["roles"]["same"]["model"], "new")
            self.assertNotIn("api_key", saved["roles"]["moved"])
            self.assertEqual(saved["roles"]["cleared"]["api_key"], "")
            self.assertNotIn("api_key", imported["same"])

    def test_round_trip_only_overrides_and_retains_advanced_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            config = type("Config", (ClientConfig,), {"paste_apps": ["custom.exe"]})
            save_overrides({"addr": "axolotl", "port": 6016, "input_device": "USB 麥克風"}, path)
            self.assertEqual(apply_overrides(config, path), {
                "addr": "axolotl", "port": "6016", "input_device": "USB 麥克風",
            })
            self.assertEqual(config.addr, "axolotl")
            self.assertEqual(config.paste_apps, ["custom.exe"])
            self.assertNotIn("paste", load_overrides(path))
            save_overrides({}, path)
            self.assertEqual(load_overrides(path), {})

    def test_invalid_save_leaves_previous_file_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_overrides({"addr": "axolotl"}, path)
            before = path.read_bytes()
            with self.assertRaises(SettingsError):
                save_overrides({"port": 0}, path)
            self.assertEqual(path.read_bytes(), before)
            with patch("fork_client.settings.os.replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    save_overrides({"addr": "new-host"}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(set(path.parent.iterdir()), {path, path.with_name("settings.json.lock")})

    def test_rejects_corrupt_and_unknown_version_without_rewriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for contents in ("{broken", json.dumps({"version": 99, "overrides": {}})):
                path.write_text(contents, encoding="utf-8")
                with self.assertRaises(SettingsError):
                    load_overrides(path)
                self.assertEqual(path.read_text(encoding="utf-8"), contents)

    def test_validation_rejects_wrong_types_and_out_of_range_values(self):
        for overrides in (
            {"port": True}, {"port": "9" * 5000}, {"threshold": 10**1000},
            {"threshold": float("nan")}, {"threshold": -0.1}, {"paste": 1},
            {"addr": "[axolotl]"}, {"addr": "[127.0.0.1]"},
            {"addr": "ws://axolotl:6016"}, {"addr": "axolotl/path"},
            {"input_device": " "}, {"language": ""}, {"paste_apps": ["valid.exe", 1]},
        ):
            with self.subTest(field=next(iter(overrides))):
                with self.assertRaises(SettingsError):
                    validate(overrides)

    def test_shortcuts_reject_duplicates_and_all_disabled(self):
        shortcut = copy.deepcopy(ClientConfig.shortcuts[0])
        for shortcuts in ([shortcut, shortcut], [{**shortcut, "enabled": False}], []):
            with self.assertRaises(SettingsError):
                validate({"shortcuts": shortcuts})
        values = effective_settings(ClientConfig, {"shortcuts": [shortcut]})
        values["shortcuts"][0]["key"] = "f12"
        self.assertEqual(ClientConfig.shortcuts[0]["key"], "caps_lock")

    def test_ipv6_and_hostname_urls(self):
        self.assertEqual(websocket_url("axolotl", 6016), "ws://axolotl:6016")
        for host in ("::1", "[::1]"):
            self.assertEqual(websocket_url(host, "6016"), "ws://[::1]:6016")

    def test_shortcut_combinations_normalize_and_round_trip(self):
        keys = (" ` + 1 ", "F3 + F1 + F2", "F13", "F14", "ctrl + Shift + A", "vk_255", "numpad_add")
        shortcuts = [{**ClientConfig.shortcuts[0], "key": key} for key in keys]
        original = copy.deepcopy(shortcuts)
        expected = [normalize_shortcut(key) for key in keys]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_overrides({"shortcuts": shortcuts}, path)
            self.assertEqual([item["key"] for item in load_overrides(path)["shortcuts"]], expected)
            config = type("Config", (ClientConfig,), {})
            apply_overrides(config, path)
            self.assertEqual([item["key"] for item in config.shortcuts], expected)
        self.assertEqual(shortcuts, original)

    def test_shortcut_validation_rejects_equivalent_chords_and_invalid_tokens(self):
        base = ClientConfig.shortcuts[0]
        for key in ("f1++f2", "f25", "ctrl+control+a", "vk_0", "vk_65536", "f1+", "x1", "f1+x2"):
            with self.subTest(key=key), self.assertRaises(SettingsError):
                validate({"shortcuts": [{**base, "key": key}]})
        for first, second in (("f1+F2", "f2+f1"), ("Ctrl+A", "a+CONTROL")):
            with self.subTest(first=first), self.assertRaises(SettingsError):
                validate({"shortcuts": [{**base, "key": first}, {**base, "key": second}]})

    def test_legacy_literal_plus_settings_load_without_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({"version": 1, "overrides": {"shortcuts": [
                {**ClientConfig.shortcuts[0], "key": "+"},
            ], "addr": "existing-host"}}), encoding="utf-8")
            loaded = load_overrides(path)
            self.assertEqual(loaded["shortcuts"][0]["key"], "plus")
            self.assertEqual(loaded["addr"], "existing-host")

    def test_settings_mode_does_not_import_client_runtime(self):
        ui = SimpleNamespace(run_settings=Mock(return_value=False))
        with patch.dict("sys.modules", {"fork_client.settings_ui": ui, "core.client": None}):
            self.assertEqual(start_client.main(["--settings"]), 0)
        ui.run_settings.assert_called_once_with()

    def test_windows_first_run_cancel_exits_before_loading_hooks(self):
        ui = SimpleNamespace(run_settings=Mock(return_value=False))
        with tempfile.TemporaryDirectory() as directory:
            user_dir = Path(directory) / "user"
            with patch.dict(os.environ, {
                "CAPSWRITER_CLIENT_SETTINGS": str(Path(directory) / "new.json"),
                "CAPSWRITER_USER_DIR": str(user_dir),
            }):
                with patch.dict("sys.modules", {"fork_client.settings_ui": ui, "core.client": None}):
                    with patch.object(start_client.sys, "platform", "win32"):
                        self.assertEqual(start_client.main([]), 0)
            # Cancelling first-run setup leaves user files untouched.
            self.assertFalse(user_dir.exists())
            self.assertFalse((Path(directory) / "new.json").exists())
        ui.run_settings.assert_called_once_with(first_run=True)


class ConnectionProbeTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_handshake_sends_no_audio_and_closes_connection(self):
        try:
            import websockets
        except ImportError:
            self.skipTest("websockets is not installed")
        received = []
        closed = asyncio.Event()

        async def handler(socket):
            try:
                async for message in socket:
                    received.append(message)
            finally:
                closed.set()

        async with websockets.serve(handler, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            await probe_connection("127.0.0.1", port)
            await asyncio.wait_for(closed.wait(), timeout=2)
        self.assertEqual(received, [])

    async def test_practice_sends_one_bounded_audio_message_and_accepts_final_result(self):
        try:
            import websockets
            from core.protocol import AudioMessage, RecognitionMessage
        except ImportError as exc:
            self.skipTest(str(exc))

        from base64 import b64decode

        messages = []

        async def handler(socket):
            audio = AudioMessage.from_dict(json.loads(await socket.recv()))
            messages.append(audio)
            result = RecognitionMessage(audio.task_id, False, 4, 1, 2, 3, "暫定文字")
            await socket.send(result.to_json())
            result.is_final = True
            result.task_id = "other-task"
            await socket.send(result.to_json())
            result.task_id = audio.task_id
            result.text = "CapsWriter 試講成功"
            await socket.send(result.to_json())

        async with websockets.serve(handler, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            draft = {"addr": "127.0.0.1", "port": port, "language": "chinese", "context": "CapsWriter"}
            result = await transcribe_sample(draft, b"\0" * (4 * 16_000 * 4), 1, threading.Event())

        self.assertEqual(result, "CapsWriter 試講成功")
        audio, = messages
        self.assertEqual((audio.source, audio.is_final, audio.language, audio.context), ("mic", True, "chinese", "CapsWriter"))
        self.assertEqual(len(b64decode(audio.data)), 4 * 16_000 * 4)

    async def test_cancel_in_flight_practice_closes_connection(self):
        try:
            import websockets
            from core.protocol import AudioMessage  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        cancelled = threading.Event()
        closed = asyncio.Event()

        async def handler(socket):
            await socket.recv()
            cancelled.set()
            await socket.wait_closed()
            closed.set()

        async with websockets.serve(handler, "127.0.0.1", 0, subprotocols=["binary"]) as server:
            port = server.sockets[0].getsockname()[1]
            draft = {"addr": "127.0.0.1", "port": port, "language": "auto", "context": ""}
            result = await transcribe_sample(draft, b"\0" * 4, 1, cancelled)
            await asyncio.wait_for(closed.wait(), timeout=3)
        self.assertEqual(result, "")


class MicrophonePracticeTest(unittest.TestCase):
    def test_disconnected_saved_microphone_points_back_to_device_selection(self):
        try:
            import numpy  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))

        sounddevice = SimpleNamespace(query_devices=Mock(return_value=[]), query_hostapis=Mock(return_value=[]))
        selection = {"name": "USB Mic", "hostapi": "Windows WASAPI"}
        with patch.dict("sys.modules", {"sounddevice": sounddevice}):
            with self.assertRaisesRegex(DiagnosticError, "找不到.*錄音與快捷鍵.*重新整理"):
                microphone_sample(selection, threading.Event(), Mock())
            sounddevice.query_devices.side_effect = ValueError("No input device matching 'USB Mic'")
            with self.assertRaisesRegex(DiagnosticError, "USB Mic.*錄音與快捷鍵.*重新整理"):
                microphone_sample("USB Mic", threading.Event(), Mock())

    def test_replay_sends_capture_once_and_pads_last_output_block(self):
        try:
            import numpy as np
        except ImportError as exc:
            self.skipTest(str(exc))
        from contextlib import contextmanager

        class CallbackStop(Exception):
            pass

        output = np.full((4, 1), np.nan, dtype=np.float32)

        @contextmanager
        def stream(**kwargs):
            self.assertEqual((kwargs["samplerate"], kwargs["channels"]), (16_000, 1))
            kwargs["callback"](output[:2], 2, None, None)
            with self.assertRaises(CallbackStop):
                kwargs["callback"](output[2:], 2, None, None)
            kwargs["finished_callback"]()
            yield

        sounddevice = SimpleNamespace(OutputStream=stream, CallbackStop=CallbackStop)
        samples = np.array([-0.25, 0.5, 0.75], dtype="<f4").tobytes()
        with patch.dict("sys.modules", {"sounddevice": sounddevice}):
            replay_sample(samples, threading.Event())
        np.testing.assert_array_equal(output[:, 0], [-0.25, 0.5, 0.75, 0])

    def test_stopping_local_replay_aborts_and_closes_output(self):
        try:
            import numpy  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        from contextlib import contextmanager

        cancelled = threading.Event()
        output = Mock()

        @contextmanager
        def stream(**_kwargs):
            cancelled.set()
            try:
                yield output
            finally:
                output.close()

        with patch.dict("sys.modules", {"sounddevice": SimpleNamespace(OutputStream=stream)}):
            replay_sample(b"\0" * 4, cancelled)
        output.abort.assert_called_once_with()
        output.close.assert_called_once_with()

    def test_closed_capture_sends_exactly_four_seconds_of_mono_pcm(self):
        try:
            import numpy as np
        except ImportError as exc:
            self.skipTest(str(exc))

        for level in (0, 0.125):
            with self.subTest(level=level):
                def stream(**kwargs):
                    self.assertEqual(kwargs["device"], "USB Mic")
                    self.assertEqual(kwargs["samplerate"], 48_000)
                    data = np.full((48_000 * 5, 2), level, dtype=np.float32)
                    kwargs["callback"](data, len(data), None, None)
                    return input_stream

                from contextlib import nullcontext

                input_stream = nullcontext()
                sounddevice = SimpleNamespace(
                    query_devices=Mock(return_value={"max_input_channels": 2}),
                    InputStream=stream,
                )
                report = Mock()
                with patch.dict("sys.modules", {"sounddevice": sounddevice}):
                    if level:
                        sample = microphone_sample("USB Mic", threading.Event(), report)
                        samples = np.frombuffer(sample, dtype="<f4")
                        self.assertEqual(len(samples), 4 * 16_000)
                        self.assertTrue((samples == level).all())
                    else:
                        with self.assertRaisesRegex(DiagnosticError, "沒有收到聲音"):
                            microphone_sample("USB Mic", threading.Event(), report)
                report.assert_called_once_with(level)


if __name__ == "__main__":
    unittest.main()
