"""Integrated operator routes must preserve API auth and disclose only counters."""
import importlib.util
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

SERVER_DEPS_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("fastapi", "httpx", "multipart"))

if SERVER_DEPS_AVAILABLE:
    from fastapi.testclient import TestClient

    from fork_server.http_api import api
    from fork_server.http_api.web_console import mount_web_console


@unittest.skipUnless(SERVER_DEPS_AVAILABLE, "FastAPI test dependencies are not installed")
class OperationsTest(unittest.TestCase):
    def test_split_backend_readiness_and_model_list(self):
        with (
            patch.object(api.Config, "http_api_key", "desktop-operator", create=True),
            patch.object(api.InferenceClient, "configured") as configured,
            patch.object(api, "_native_model_available", return_value=True),
            patch.object(api.task_router, "is_bound", return_value=True),
            patch.object(api.task_router, "recognizer_process_alive", return_value=True),
            patch.object(api.shutil, "which", return_value="ffmpeg"),
            TestClient(api.create_app()) as client,
        ):
            headers = {"Authorization": "Bearer desktop-operator"}
            models = client.get("/v1/models", headers=headers).json()["data"]
            self.assertEqual([model["id"] for model in models], ["whisper-1"])
            for available in (False, True):
                configured.return_value.ready.return_value = available
                response = client.get("/ready")
                self.assertEqual(response.status_code, 200 if available else 503)
                self.assertIs(response.json()["checks"]["inferencer_ready"], available)
                overview = client.get("/v1/admin/overview", headers=headers).json()
                self.assertEqual(response.json(), overview["readiness"])

    def test_monitor_uses_key_and_never_reflects_uploads(self):
        with patch.object(api.Config, "http_api_key", "desktop-operator", create=True), TestClient(api.create_app()) as client:
            route = "/v1/admin/overview"
            self.assertEqual(client.get(route).status_code, 401)
            self.assertEqual(client.post("/v1/audio/transcriptions", content=b"separate secret").status_code, 401)
            key = {"Authorization": "Bearer desktop-operator", "Origin": str(client.base_url)}
            with patch.object(api.task_router, "recognizer_process_alive", return_value=False):
                response = client.post("/v1/audio/transcriptions", headers=key, content=b"private content")
                self.assertEqual(response.status_code, 503)
                result = client.get(route, headers=key)
            self.assertEqual(result.headers["Cache-Control"], "no-store")
            self.assertEqual(result.json()["totals"], {"succeeded": 0, "failed": 1})
            self.assertEqual(result.json()["metrics"][-1]["failed"], 1)
            self.assertEqual(result.json()["readiness"]["status"], "degraded")
            self.assertIn(503, [event["status"] for event in result.json()["events"]])
            for sensitive in ("private content", "separate secret", "desktop-operator"):
                self.assertNotIn(sensitive, result.text)

    def test_console_assets_own_only_their_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            web = Path(temp)
            assets = web / "assets"
            assets.mkdir()
            (assets / "bundle.js").write_text("console.log('test')", encoding="utf-8")
            (web / "index.html").write_text("<main>CapsWriter</main>", encoding="utf-8")
            app = api.create_app()
            # Override the same route registration in a clean FastAPI host
            # to avoid depending on a local npm build.
            from fastapi import FastAPI
            site = FastAPI()
            mount_web_console(site, web)
            with TestClient(site) as client:
                response = client.get("/")
                self.assertEqual(response.status_code, 200)
                self.assertIn("Content-Security-Policy", response.headers)
                self.assertIn("window.location.origin", client.get("/config.js").text)
                self.assertEqual(client.get("/assets/bundle.js").status_code, 200)
                self.assertEqual(client.get("/v1/missing").status_code, 404)
            self.assertTrue(any(getattr(route, "path", "") == "/health" for route in app.routes))
