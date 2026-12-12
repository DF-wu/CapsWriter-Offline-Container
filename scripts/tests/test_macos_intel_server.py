"""Portable contracts for the Intel Ventura server profile."""
from argparse import Namespace
import hashlib
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from fork_server import native_macos as native, native_macos_cli as cli
from fork_server.qwen_override import BACKEND_ENV, SOURCE_ENV, configured_qwen_override, full_gguf_backend


class NativeMacServerTest(unittest.TestCase):
    def test_host_eligibility(self):
        native.check_host("13.5", "x86_64", "AVX2 FMA F16C", 16 << 30)
        native.check_host("13.7.8", "x86_64", "SSE F16C\nAVX2 FMA", 16 << 30)
        for version, arch, features, memory in (
            ("13.2.1", "x86_64", "AVX2 FMA F16C", 16 << 30),
            ("13.3", "x86_64", "AVX2 FMA F16C", 16 << 30),
            ("13.4.1", "x86_64", "AVX2 FMA F16C", 16 << 30),
            ("14.0", "x86_64", "AVX2 FMA F16C", 16 << 30),
            ("13.7.8", "arm64", "AVX2 FMA F16C", 16 << 30),
            ("13.7.8", "x86_64", "AVX2 F16C", 16 << 30),
            ("13.7.8", "x86_64", "AVX2 FMA F16C", 8 << 30),
        ):
            with self.subTest(version=version, arch=arch, features=features, memory=memory):
                with self.assertRaises(ValueError):
                    native.check_host(version, arch, features, memory)

    def test_physical_index_and_disambiguation(self):
        self.assertEqual(native.select_device("2\tAMD Radeon Pro 560\n"), (2, "AMD Radeon Pro 560"))
        multiple = "2\tAMD Radeon Pro 560\n4\tAMD Radeon Pro 560X\n"
        self.assertEqual(native.select_device(multiple, 4), (4, "AMD Radeon Pro 560X"))
        for output, index in (
            (multiple, None), (multiple, 0), ("", None), ("0\tIntel HD Graphics 630\n", None),
            ("2\tAMD Radeon Pro 560\n2\tAMD Radeon Pro 560X\n", 2),
        ):
            with self.assertRaises(ValueError):
                native.select_device(output, index)

    def test_vulkan_settings_do_not_leak_into_existing_backends(self):
        with patch.object(native.sys, "platform", "linux"), patch.dict(native.os.environ, {native.STATE_ENV: "1"}):
            self.assertEqual(full_gguf_backend({}), "cpu")
            self.assertEqual(full_gguf_backend({BACKEND_ENV: "cuda"}), "cuda")
            with self.assertRaises(ValueError):
                full_gguf_backend({BACKEND_ENV: "vulkan"})
            self.assertEqual(native.vulkan_options(), {})

    def test_profiles_use_upstream_model_pins_and_reject_corruption(self):
        for alias, suffix, digest, size in (
            ("musci-q4_k", "-q4_k-imatrix.gguf",
             "9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb", 1_607_208_832),
            ("musci-q8_0", "-q8_0.gguf",
             "9ae6398b9c84765ca7f0df34ade7aae3dfc8fb05ae6dcdd24e4e83b3fc075971", 2_506_723_200),
        ):
            m, path = cli.model_asset(alias)
            self.assertEqual((m.sha256, m.size), (digest, size))
            self.assertTrue(path.name.endswith(suffix))
            with patch.object(native, "active", return_value=True):
                self.assertEqual(configured_qwen_override({SOURCE_ENV: alias}).model_path, path)
        with tempfile.TemporaryDirectory() as folder:
            asset = Path(folder) / "checkpoint.gguf"
            asset.write_bytes(b"GGUF")
            m = Namespace(size=4, sha256=hashlib.sha256(b"GGUF").hexdigest())
            cli.verify_asset(asset, m)
            asset.write_bytes(b"bad!")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                cli.verify_asset(asset, m)
            asset.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                cli.verify_asset(asset, m)

    def test_launch_filters_passthrough_and_cpu_cannot_select_a_device(self):
        args = Namespace(backend="vulkan", model="musci-q4_k", trace_vulkan=True, device=3, port=6016)
        with (patch.object(cli, "verify_asset"), patch.object(cli, "probe", return_value="3\tAMD Radeon Pro 560\n"),
              patch.object(Path, "is_file", return_value=True), patch.object(cli.os, "access", return_value=True),
              patch.dict(cli.os.environ, {"CRISPASR_N_GPU_LAYERS": "0", "GGML_VK_VISIBLE_DEVICES": "0",
                                          "CAPSWRITER_HTTP_API_ENABLED": "1", "MVK_CONFIG_LOG_LEVEL": "0"})):
            env = cli.server_environment(args)
            self.assertEqual(env[native.DEVICE_ENV], "3\tAMD Radeon Pro 560")
            self.assertEqual(env[native.TRACE_ENV], "1")
            for name in ("CRISPASR_N_GPU_LAYERS", "GGML_VK_VISIBLE_DEVICES", "CAPSWRITER_HTTP_API_ENABLED",
                         "MVK_CONFIG_LOG_LEVEL"):
                self.assertNotIn(name, env)
            args.backend = "cpu"
            with self.assertRaisesRegex(ValueError, "require --backend vulkan"):
                cli.server_environment(args)

    def test_localized_guides_expose_the_same_commands(self):
        guides = [(native.ROOT / "docs" / locale / "macos-intel-server.md").read_text(encoding="utf-8")
                  for locale in ("en", "zh-TW")]
        self.assertEqual(*(re.findall(r"(?m)^/bin/bash scripts/macos-intel\.sh .+$", guide) for guide in guides))
        for locale in ("en", "zh-TW"):
            support = (native.ROOT / "docs" / locale / "support-security.md").read_text(encoding="utf-8")
            status = ("Supported on Ventura 13.5 and later 13.x" if locale == "en"
                      else "支援 Ventura 13.5 及其後的 13.x 版本")
            self.assertIn(f"(macos-intel-server.md) | {status} |", support)
