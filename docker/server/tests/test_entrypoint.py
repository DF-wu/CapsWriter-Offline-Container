# coding: utf-8

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ENTRYPOINT = ROOT / "docker/server/entrypoint.sh"


class EntrypointTest(unittest.TestCase):
    def test_cohere_skips_split_model_probes_and_enforces_hardware(self) -> None:
        for backend, code, log in ((" CPU ", 0, "CrispASR CPU backend"),
                                   ("cuda", 2, "conflicts with CPU-only"),
                                   ("vulkan", 2, "CAPSWRITER_COHERE_BACKEND")):
            with self.subTest(backend=backend):
                result = subprocess.run(
                    ["sh", str(ENTRYPOINT), "true"], capture_output=True, text=True, cwd=ROOT,
                    env={"PATH": os.environ["PATH"], "CAPSWRITER_MODEL_TYPE": " COHERE-TRANSCRIBE-2.0 ",
                         "CAPSWRITER_COHERE_BACKEND": backend, "CAPSWRITER_QWEN_GGUF_BACKEND": "cuda",
                         "CAPSWRITER_INFERENCE_HARDWARE": "cpu", "CAPSWRITER_LLAMA_BACKEND": "invalid"},
                )
                self.assertEqual(result.returncode, code)
                self.assertIn(log, result.stdout + result.stderr)

    def test_entrypoint_shell_syntax_is_valid(self) -> None:
        subprocess.run(["sh", "-n", ENTRYPOINT.as_posix()], check=True)

    def test_full_gguf_selector_and_forced_cpu_conflict(self) -> None:
        for backend, hardware, expected_code, expected_log in (
            ("cpu", "gpu", 0, "CrispASR CPU backend"),
            (" CUDA ", " CPU ", 2, "conflicts with CPU-only"),
            ("vulkan", "auto", 2, "must be cpu or cuda"),
        ):
            with self.subTest(backend=backend, hardware=hardware):
                result = subprocess.run(
                    ["sh", str(ENTRYPOINT), "true"], capture_output=True, text=True, check=False,
                    cwd=ROOT, env={"PATH": os.environ["PATH"],
                         "CAPSWRITER_MODEL_TYPE": " QWEN_ASR ", "CAPSWRITER_QWEN_GGUF_SOURCE": "musci-q4_k",
                         "CAPSWRITER_QWEN_GGUF_BACKEND": backend, "CAPSWRITER_INFERENCE_HARDWARE": hardware},
                )
                self.assertEqual(result.returncode, expected_code)
                self.assertIn(expected_log, result.stdout + result.stderr)

    def test_qwen_cpu_presets_force_cpu_backend(self) -> None:
        script = ENTRYPOINT.read_text(encoding="utf-8")

        self.assertIn('model_type="${CAPSWRITER_MODEL_TYPE:-qwen_asr}"', script)
        self.assertIn(
            '[ "$model_type" = "qwen_asr" ] && [ "$qwen_preset" = "cpu_only" ]',
            script,
        )
        self.assertIn(
            '[ "$model_type" = "qwen_asr" ] && [ "$qwen_preset" = "low_vram_gpu" ]',
            script,
        )
        self.assertIn('export CAPSWRITER_LLAMA_BACKEND="cpu"', script)
        self.assertIn('export CAPSWRITER_QWEN_VULKAN_ENABLE="false"', script)
        self.assertIn('export CAPSWRITER_QWEN_USE_CUDA="false"', script)
        self.assertIn('export CAPSWRITER_QWEN_USE_CUDA="true"', script)

    def test_gpu_bootstrap_failure_retries_and_probes_full_cpu_backend(self) -> None:
        script = ENTRYPOINT.read_text(encoding="utf-8")

        self.assertIn("prepare_and_probe_cpu_fallback()", script)
        self.assertIn(
            "if ! python /app/docker/server/download_models.py; then",
            script,
        )
        self.assertIn("selected GPU backend bootstrap failed", script)
        self.assertIn("prepare_and_probe_cpu_fallback", script)
        self.assertIn("full CPU backend probe failed; refusing to start", script)
        self.assertRegex(
            script,
            r"(?s)prepare_and_probe_cpu_fallback\(\).*?fallback_to_cpu.*?"
            r"download_models\.py.*?probe_backend\.py",
        )


if __name__ == "__main__":
    unittest.main()
