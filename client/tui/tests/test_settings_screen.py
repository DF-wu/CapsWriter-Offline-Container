"""Terminal integration coverage for reading and saving server settings."""

import json
import unittest

import httpx
from textual.widgets import Button, Input, Select, Static

from client.tui.api import CapsWriterApi
from client.tui.app import CapsWriterTui
from client.tui.recorder import UnavailableRecorder
from client.tui.settings_screen import ServerSettingsScreen


def snapshot(*, upload=None, revision="revision-1"):
    return {
        "enabled": True, "restart_required": upload is not None, "revision": revision,
        "fields": [
            {
                "key": "max_upload_mb", "type": "integer", "minimum": 1, "maximum": 1024,
                "label": "上傳上限", "value": 100, "next_value": upload or 100,
                "saved_value": upload, "source": "default",
            },
            {
                "key": "format_num", "type": "boolean", "value": False,
                "next_value": False, "source": "environment", "saved_value": True,
                "environment_variable": "CAPSWRITER_FORMAT_NUM", "overridden_by_environment": True,
            },
            {
                "key": "model_type", "type": "string", "value": "qwen_asr",
                "next_value": "qwen_asr", "choices": ["qwen_asr", "fun_asr_nano"],
                "saved_value": None, "source": "default",
            },
        ],
    }


class ServerSettingsScreenTest(unittest.IsolatedAsyncioTestCase):
    def make_app(self, handler, *, open_settings=False):
        transport = httpx.MockTransport(handler)
        return CapsWriterTui(
            base_url="http://capswriter.invalid/capswriter/v1",
            initial_api_key="settings-secret",
            open_settings=open_settings,
            api_factory=lambda url, key: CapsWriterApi(url, key, transport=transport),
            recorder=UnavailableRecorder("test"),
        )

    async def open(self, app, pilot):
        await pilot.press("f2")
        await app.workers.wait_for_complete()
        await pilot.pause()
        self.assertIsInstance(app.screen, ServerSettingsScreen)
        return app.screen

    async def test_sparse_patch_revision_reset_and_environment_lock(self):
        calls = []

        def handler(request):
            self.assertEqual(request.url.path, "/capswriter/v1/settings")
            self.assertEqual(request.headers["authorization"], "Bearer settings-secret")
            if request.method == "GET":
                return httpx.Response(200, json=snapshot(upload=140))
            body = json.loads(request.content)
            calls.append(body)
            return httpx.Response(200, json=snapshot(revision="revision-2"))

        app = self.make_app(handler)
        async with app.run_test(size=(104, 39)) as pilot:
            screen = await self.open(app, pilot)
            self.assertTrue(screen.query_one("#settings-value-1", Select).disabled)
            self.assertEqual(screen.query_one("#settings-value-2", Select).value, None)
            # Textual suppresses a second click during its 200 ms flash.
            save = screen.query_one("#settings-save", Button)
            save.active_effect_duration = 0
            field = screen.query_one("#settings-value-0", Input)
            field.value = "1025"
            await pilot.pause()
            await pilot.click("#settings-save")
            self.assertFalse(calls)
            self.assertIn("valid number", str(screen.query_one("#settings-status", Static).content))

            field.value = ""
            await pilot.pause()
            await pilot.click("#settings-save")
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(calls, [{"values": {"max_upload_mb": None}, "revision": "revision-1"}])
            self.assertIn("Settings saved", str(screen.query_one("#settings-status", Static).content))

    async def test_conflict_preserves_draft_and_requires_explicit_reload(self):
        requests = 0

        def handler(request):
            nonlocal requests
            requests += 1
            if request.method == "GET":
                return httpx.Response(200, json=snapshot())
            return httpx.Response(409, json={"error": {"message": "stale"}})

        app = self.make_app(handler)
        async with app.run_test(size=(86, 30)) as pilot:
            screen = await self.open(app, pilot)
            screen.query_one("#settings-value-0", Input).value = "200"
            await pilot.pause()
            await pilot.press("escape")
            self.assertIs(app.screen, screen)
            await pilot.click("#settings-save")
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(screen.query_one("#settings-value-0", Input).value, "200")
            self.assertTrue(screen.query_one("#settings-save", Button).disabled)
            self.assertIn("changed on the server", str(screen.query_one("#settings-status", Static).content))
            await pilot.click("#settings-reload")
            await app.workers.wait_for_complete()
            await pilot.pause()
            self.assertEqual(screen.query_one("#settings-value-0", Input).value, "")
            self.assertEqual(requests, 3)
            await pilot.press("escape")
            self.assertIsNot(app.screen, screen)

    async def test_disabled_auth_and_invalid_schema_show_guidance(self):
        cases = (
            (200, {"enabled": False}, "CAPSWRITER_SETTINGS_PATH"),
            (401, {"error": {"message": "settings-secret"}}, "valid API key"),
            (200, {"enabled": True, "fields": []}, "invalid settings schema"),
        )
        for status, payload, message in cases:
            with self.subTest(status=status, payload=payload):
                app = self.make_app(lambda _: httpx.Response(status, json=payload), open_settings=True)
                async with app.run_test(size=(104, 30)) as pilot:
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    screen = app.screen
                    self.assertIsInstance(screen, ServerSettingsScreen)
                    rendered = str(screen.query_one("#settings-status", Static).content)
                    self.assertIn(message, rendered)
                    self.assertNotIn("settings-secret", rendered)
                    self.assertTrue(screen.query_one("#settings-save", Button).disabled)
