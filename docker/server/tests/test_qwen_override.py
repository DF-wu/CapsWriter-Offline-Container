"""Contract and Linux cache regressions for community Qwen GGUF bootstrap."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from docker.server import download_models
from fork_server.qwen_override import (
    MAX_TOKENS_ENV, SHA256_ENV, SOURCE_ENV, TEMPERATURE_ENV,
    configured_qwen_override, crisp_runtime_variant, full_gguf_decode_options,
)


class OverrideConfigTest(unittest.TestCase):
    def test_cpu_runtime_checks_every_visible_cpu(self):
        with patch("fork_server.qwen_override.sys.platform", "linux"), patch.object(
            Path, "read_text", return_value="flags : avx2 fma f16c\nflags : avx2 fma f16c\n",
        ):
            self.assertEqual(crisp_runtime_variant(), "cpu")
        with patch("fork_server.qwen_override.sys.platform", "linux"), patch.object(
            Path, "read_text", return_value="flags : avx2 fma f16c\nflags : fma\n",
        ):
            self.assertEqual(crisp_runtime_variant(), "cpu-legacy")
        _, modern = download_models._crisp_asset("cpu")
        _, legacy = download_models._crisp_asset("cpu-legacy")
        self.assertNotEqual(modern.target_dir, legacy.target_dir)
        self.assertNotEqual(modern.required_sha256[0], legacy.required_sha256[0])
        for asset in (modern, legacy):
            self.assertTrue(
                {"LICENSE", "THIRD_PARTY_NOTICES.txt"}.issubset(file.name for file in asset.required_files)
            )

    def test_default_and_pinned_musci(self):
        self.assertIsNone(configured_qwen_override({}))
        q4 = configured_qwen_override({SOURCE_ENV: "musci-q4_k"})
        q8 = configured_qwen_override({SOURCE_ENV: "musci-q8_0"})
        self.assertIn("/resolve/b6b266e1b268b6ed1234eacd585f8ea4dc50508f/", q4.url)
        self.assertEqual(q4.size, 1_490_915_200)
        self.assertEqual(q8.size, 2_506_723_200)
        self.assertNotEqual(q4.cache_dir, q8.cache_dir)
        self.assertEqual(configured_qwen_override({SOURCE_ENV: "local"}).model_path,
                         Path("models/Qwen3-ASR/custom.gguf"))

    def test_hub_file_link_and_external_digest(self):
        blob = "https://huggingface.co/someone/test/blob/90f9c66/model.gguf"
        override = configured_qwen_override({SOURCE_ENV: blob})
        self.assertEqual(override.url, blob.replace("/blob/", "/resolve/"))
        self.assertEqual(configured_qwen_override({SOURCE_ENV: blob + "?download=true"}), override)
        file_url = "https://releases.example.org/model.gguf"
        with self.assertRaisesRegex(ValueError, SHA256_ENV):
            configured_qwen_override({SOURCE_ENV: file_url})
        with self.assertRaisesRegex(ValueError, SOURCE_ENV):
            configured_qwen_override({SOURCE_ENV: blob + "?token=secret"})
        custom = {SOURCE_ENV: file_url, SHA256_ENV: "a" * 64}
        other = dict(custom, **{SHA256_ENV: "b" * 64})
        self.assertNotEqual(configured_qwen_override(custom).cache_dir,
                            configured_qwen_override(other).cache_dir)

    def test_full_gguf_decoder_settings_validate_before_download(self):
        self.assertEqual(full_gguf_decode_options({}), {"temperature": 0.0, "max_tokens": None})
        self.assertEqual(full_gguf_decode_options({TEMPERATURE_ENV: "0.1", MAX_TOKENS_ENV: "96"}),
                         {"temperature": 0.1, "max_tokens": 96})
        for env in ({TEMPERATURE_ENV: "nan"}, {MAX_TOKENS_ENV: "0"}, {MAX_TOKENS_ENV: "12.5"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                full_gguf_decode_options(env)


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and hasattr(os, "pread"), "POSIX cache paths")
class OverrideCacheTest(unittest.TestCase):
    def test_corrupted_cached_file_is_rejected_and_bad_download_is_not_promoted(self):
        content = b"GGUF\x03\0\0\0" + b"\0" * 16
        digest = hashlib.sha256(content).hexdigest()
        with TemporaryDirectory() as directory, patch(
            "fork_server.qwen_override.CACHE_ROOT", Path(directory) / "model-cache",
        ):
            source = configured_qwen_override({SOURCE_ENV: "https://site.example/file.gguf", SHA256_ENV: digest})
            with patch.object(download_models, "_download", side_effect=lambda url, dst, **kw: dst.write_bytes(content)):
                download_models._prepare_override_model(source)
            self.assertTrue(download_models._override_ready(source))
            source.model_path.write_bytes(b"GGUF\x03\0\0\0" + b"x" * 16)
            self.assertFalse(download_models._override_ready(source))
            with patch.object(
                download_models, "_download",
                side_effect=lambda url, dst, **kw: dst.write_bytes(b"GGUF\x03\0\0\0" + b"y" * 16),
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    download_models._prepare_override_model(source)
            self.assertEqual(source.model_path.read_bytes(), b"GGUF\x03\0\0\0" + b"x" * 16)
            self.assertEqual(list(source.cache_dir.parent.glob(".model-*")), [])

    def test_model_type_dispatch_skips_default_qwen_download(self):
        with patch.dict(os.environ, {
            "CAPSWRITER_MODEL_TYPE": "qwen_asr",
            SOURCE_ENV: "musci-q4_k",
        }, clear=True), patch.object(download_models, "_prepare_qwen_override", return_value=0) as prepare, patch.object(
            download_models, "_runtime_assets_ready",
        ) as default_assets:
            self.assertEqual(download_models.main(), 0)
        self.assertEqual(prepare.call_args.args[0].size, 1_490_915_200)
        default_assets.assert_not_called()
