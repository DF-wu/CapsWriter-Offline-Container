from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from client.cli.capswriter_cli import ApiConfig, ApiError
from scripts import benchmark_asr as benchmark


class BenchmarkMetricsTest(unittest.TestCase):
    def test_normalizes_and_scores_mandarin_english_and_mixed_speech(self):
        self.assertEqual(benchmark.tokenize("臺灣，ＡＢＣ２！", "cer"), tuple("臺灣abc2"))
        self.assertEqual(benchmark.tokenize("You’re on-line.", "wer"), ("you're", "on", "line"))
        self.assertEqual(benchmark.tokenize("開啟CapsWriter３。", "mer"), ("開", "啟", "capswriter3"))
        self.assertEqual(benchmark.tokenize("𠮷野", "mer"), ("𠮷", "野"))
        self.assertEqual(benchmark.edit_distance(("甲", "乙"), ("甲", "丙", "丁")), 2)
        self.assertEqual(benchmark.edit_distance(("甲", "乙"), ()), 2)

    def test_percentiles_use_nearest_rank(self):
        self.assertEqual(
            benchmark.distribution([4, 1, 3, 2]),
            {"samples": 4, "p50": 2, "p95": 4},
        )
        self.assertIsNone(benchmark.distribution([]))

    def test_endpoints_rotate_and_quality_uses_only_successes_shared_by_all(self):
        endpoints = [
            benchmark.Endpoint(name, ApiConfig("http://127.0.0.1:6017"), "whisper-1")
            for name in ("baseline", "candidate")
        ]
        cases = [
            benchmark.Case("zh", Path("zh.wav"), "cer", ("你", "好"), duration=2),
            benchmark.Case("en", Path("en.opus"), "wer", ("hello", "world")),
        ]
        order = []

        def transcribe(endpoint, case):
            order.append((endpoint.name, case.name))
            if endpoint.name == "candidate" and case.name == "en":
                return benchmark.Trial(1.0, failure="http_503")
            return benchmark.Trial(0.5, errors=1, classification="speech_text")

        with patch.object(benchmark, "transcribe_trial", side_effect=transcribe):
            report = benchmark.evaluate(endpoints, cases, repeat=2, warmup=1)
        self.assertEqual(order[:6], [
            ("baseline", "zh"),
            ("candidate", "zh"),
            ("baseline", "zh"),
            ("candidate", "zh"),
            ("candidate", "en"),
            ("baseline", "en"),
        ])
        self.assertEqual(report["matched_trials"], 2)
        baseline, candidate = report["endpoints"]
        self.assertEqual(candidate["failed"], 2)
        self.assertEqual(candidate["rtf"], {"samples": 2, "p50": 0.25, "p95": 0.25})
        self.assertEqual(baseline["quality"], {
            "cer": {"errors": 2, "reference_tokens": 4, "rate": 0.5},
        })
        self.assertFalse(baseline["trials"][1]["comparable"])


class BenchmarkEntryPointTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.audio = self.directory / "private-audio.wav"
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 4000)
        self.manifest = self.directory / "samples.jsonl"
        self.entry = {
            "id": "case-1",
            "reference": "臺灣開啟 CapsWriter",
            "audio": self.audio.name,
            "metric": "mer",
            "language": "zh",
        }
        self.manifest.write_text(json.dumps(self.entry) + "\n", encoding="utf-8")

    def test_cli_runs_existing_multipart_transport_and_keeps_content_out_of_report(self):
        requests = []
        reference = self.entry["reference"]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, self.headers.get("Authorization"), body))
                payload = json.dumps({"text": reference, "duration": 99}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                output = StringIO()
                with patch.dict("os.environ", {"ASR_TEST_KEY": "private-api-key"}), redirect_stdout(output):
                    exit_status = benchmark.main([
                        str(self.manifest),
                        "--endpoint", f"local=http://127.0.0.1:{server.server_port}/gateway/v1",
                        "--key-env", "local=ASR_TEST_KEY",
                        "--model", "local=bench-model",
                        "--warmup", "1",
                    ])
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(exit_status, 0)
        self.assertEqual(len(requests), 2)
        for path, key, body in requests:
            self.assertEqual(path, "/gateway/v1/audio/transcriptions")
            self.assertEqual(key, "Bearer private-api-key")
            self.assertIn(b'verbose_json', body)
            self.assertIn(b'bench-model', body)
            self.assertIn(b'name="language"\r\n\r\nzh', body)
            self.assertIn(b'RIFF', body)
        raw = output.getvalue()
        for private in ("private-api-key", self.audio.name, reference, "127.0.0.1"):
            self.assertNotIn(private, raw)
        endpoint = json.loads(raw)["endpoints"][0]
        self.assertEqual(endpoint["quality"]["mer"]["rate"], 0)
        self.assertEqual(endpoint["silence_false_activations"], {"count": 0, "matched_trials": 0, "rate": None})
        trial = endpoint["trials"][0]
        self.assertAlmostEqual(trial["rtf"], trial["latency_seconds"] / 0.5)

    def test_failure_is_reported_without_server_error_text(self):
        output = StringIO()
        with (
            patch.object(benchmark, "transcribe_file", side_effect=ApiError(401, "sensitive response")),
            redirect_stdout(output),
        ):
            status = benchmark.main([str(self.manifest), "--endpoint", "local=http://127.0.0.1:6017"])
        self.assertEqual(status, 1)
        report = json.loads(output.getvalue())
        self.assertNotIn("sensitive response", output.getvalue())
        self.assertEqual(report["endpoints"][0]["trials"][0]["failure"], "http_401")
        self.assertEqual(report["matched_trials"], 0)
        self.assertIsNone(report["endpoints"][0]["blank_speech"]["rate"])

    def test_speech_omissions_and_silence_false_activations_use_matched_trials(self):
        speech = {**self.entry, "reference": "private answer", "metric": "wer"}
        silence = {"audio": self.audio.name, "case_type": "silence"}
        cases = [speech, speech, silence, silence, speech, silence]
        rows = [json.dumps({**case, "id": f"clip-{i}"}) for i, case in enumerate(cases)]
        self.manifest.write_text("\n".join(rows), encoding="utf-8")
        responses = {
            "baseline": iter(["  ", "private error", "", "spurious secret", "", "noise"]),
            "candidate": iter(["private answer", "private answer", "", "", None, None]),
        }

        def transcribe(config, *_args, **_kwargs):
            text = next(responses[config.base_url.split("/")[-1]])
            if text is None:
                raise ApiError(503, "private error")
            return SimpleNamespace(json=lambda: {"text": text})

        output = StringIO()
        with patch.object(benchmark, "transcribe_file", side_effect=transcribe), redirect_stdout(output):
            status = benchmark.main([
                str(self.manifest),
                "--endpoint", "a=http://example.test/baseline",
                "--endpoint", "b=http://example.test/candidate",
            ])
        self.assertEqual(status, 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["matched_trials"], 4)
        baseline, candidate = report["endpoints"]
        self.assertEqual(baseline["quality"], {"wer": {"errors": 3, "reference_tokens": 4, "rate": 0.75}})
        self.assertEqual(baseline["blank_speech"], {"count": 1, "matched_trials": 2, "rate": 0.5})
        self.assertEqual(baseline["silence_false_activations"], {"count": 1, "matched_trials": 2, "rate": 0.5})
        self.assertEqual(candidate["blank_speech"]["count"], 0)
        self.assertEqual(candidate["silence_false_activations"]["count"], 0)
        self.assertEqual(candidate["failed"], 2)
        self.assertEqual([t["classification"] for t in baseline["trials"]], [
            "blank_speech", "speech_text", "correct_silence", "false_activation",
            "blank_speech", "false_activation",
        ])
        self.assertIsNone(candidate["trials"][-1]["classification"])
        self.assertEqual(candidate["trials"][-1]["failure"], "http_503")
        self.assertIsNone(baseline["trials"][3]["errors"])
        for text in ("private answer", "private error", "spurious secret"):
            self.assertNotIn(text, output.getvalue())

    def test_invalid_url_does_not_echo_embedded_values(self):
        output = StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit) as error:
            benchmark.main([
                str(self.manifest),
                "--endpoint", "local=http://unused:private-password＠127.0.0.1",
            ])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("invalid API URL for endpoint local", output.getvalue())
        self.assertNotIn("private-password", output.getvalue())

    def test_manifest_checks_identifiers_and_duration(self):
        self.assertEqual(benchmark.load_manifest(self.manifest)[0].duration, 0.5)
        with self.manifest.open("a", encoding="utf-8") as manifest:
            manifest.write(json.dumps(self.entry) + "\n")
        with self.assertRaisesRegex(ValueError, "manifest line 2: duplicate case id"):
            benchmark.load_manifest(self.manifest)
        for invalid in (True, 0, -1, float("inf"), float("nan")):
            with self.subTest(duration=invalid), self.assertRaisesRegex(ValueError, "positive finite number"):
                benchmark.parse_case({**self.entry, "duration_seconds": invalid}, self.directory)
        explicit = benchmark.parse_case({**self.entry, "duration_seconds": 0.4}, self.directory)
        self.assertEqual(explicit.duration, 0.4)

    def test_only_explicit_silence_can_omit_reference_and_metric(self):
        silence = {"id": "quiet", "audio": self.audio.name, "case_type": "silence"}
        case = benchmark.parse_case(silence, self.directory)
        self.assertEqual((case.case_type, case.reference, case.metric), ("silence", (), None))
        self.assertEqual(benchmark.parse_case(self.entry, self.directory).case_type, "speech")
        for invalid in (
            {**silence, "reference": "someone spoke"},
            {**silence, "metric": "bad"},
            {**self.entry, "reference": ""},
            {**self.entry, "case_type": "speach"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                benchmark.parse_case(invalid, self.directory)

    def test_silence_only_counts_visible_punctuation_without_creating_a_speech_error_rate(self):
        silence = {"id": "room-tone", "audio": self.audio.name, "reference": "", "case_type": "silence"}
        self.manifest.write_text(json.dumps(silence), encoding="utf-8")
        output = StringIO()
        response = SimpleNamespace(json=lambda: {"text": "…"})
        with patch.object(benchmark, "transcribe_file", return_value=response), redirect_stdout(output):
            status = benchmark.main([str(self.manifest), "--endpoint", "local=http://127.0.0.1:6017"])
        self.assertEqual(status, 0)
        endpoint = json.loads(output.getvalue())["endpoints"][0]
        self.assertEqual(endpoint["quality"], {})
        self.assertEqual(endpoint["blank_speech"], {"count": 0, "matched_trials": 0, "rate": None})
        self.assertEqual(endpoint["silence_false_activations"], {"count": 1, "matched_trials": 1, "rate": 1})


if __name__ == "__main__":
    unittest.main()
