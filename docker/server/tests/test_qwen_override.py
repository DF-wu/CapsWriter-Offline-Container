"""Contract and Linux cache regressions for community Qwen GGUF bootstrap."""

import hashlib
import io
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from docker.server import download_models
from fork_server.qwen_override import (
    BACKEND_ENV, COHERE_QUANTIZATION_ENV, MAX_TOKENS_ENV, SHA256_ENV, SOURCE_ENV, TEMPERATURE_ENV,
    configured_full_gguf, configured_qwen_override, crisp_runtime_path, crisp_runtime_variant,
    full_gguf_backend, full_gguf_decode_options,
)


class OverrideConfigTest(unittest.TestCase):
    def test_invalid_cohere_settings_fail_before_weight_cleanup(self):
        for key, value in (("CAPSWRITER_COHERE_TRANSCRIPT_MODE", "unknown"),
                           (COHERE_QUANTIZATION_ENV, "q4_k_m"), ("CAPSWRITER_COHERE_FINAL_SECONDS", "65")):
            env = {"CAPSWRITER_MODEL_TYPE": "cohere-transcribe-2.0", key: value}
            with (self.subTest(key=key), patch.dict(os.environ, env, clear=True),
                  patch.object(download_models, "_prepare_full_gguf") as prepare):
                self.assertEqual(download_models.main(), 1)
                prepare.assert_not_called()

    def test_standard_transcribe_2_quantization(self):
        model = "cohere-transcribe-2.0"
        paths = set()
        for key, alias, size in (("q8_0", "Q8", 2_313_732_064), ("q6_k", "Q6K", 1_799_415_776),
                                 ("q4_k", "Q4K", 1_251_917_792)):
            source = configured_full_gguf(model, {COHERE_QUANTIZATION_ENV: key})
            self.assertEqual(source, configured_full_gguf(model, {COHERE_QUANTIZATION_ENV: f" {alias} "}))
            self.assertTrue(source.cohere)
            self.assertEqual(source.runtime_version, "0.8.60")
            self.assertEqual(source.size, size)
            self.assertRegex(source.sha256, "^[a-f0-9]{64}$")
            self.assertIn("/cohere-transcribe-2.0-GGUF/resolve/", source.url)
            self.assertTrue(source.url.endswith(f"/cohere-transcribe-2-{key}.gguf"))
            paths.add(source.model_path)
            if key == "q6_k":
                self.assertEqual(source, configured_full_gguf(model, {}))
                self.assertEqual(source, configured_full_gguf(model, {COHERE_QUANTIZATION_ENV: " "}))
        self.assertEqual(len(paths), 3)
        for other in ("cohere-transcribe-2.0-nano", "qwen_asr", "fun_asr_nano"):
            self.assertEqual(configured_full_gguf(other, {COHERE_QUANTIZATION_ENV: "invalid"}),
                             configured_full_gguf(other, {}))

    def test_cohere_pins_runtime_and_ignores_inactive_qwen_settings(self):
        paths = set()
        for model, quant, size in (
            ("cohere-transcribe-2.0", "q6_k", 1_799_415_776),
            ("cohere-transcribe-2.0-nano", "q8_0", 504_498_240),
        ):
            env = {"CAPSWRITER_MODEL_TYPE": model, SOURCE_ENV: "musci-q4_k",
                   SHA256_ENV: "inactive", TEMPERATURE_ENV: "invalid", BACKEND_ENV: "cpu",
                   "CAPSWRITER_COHERE_BACKEND": " CUDA "}
            with (self.subTest(model=model), patch.dict(os.environ, env, clear=True),
                  patch.object(download_models, "_prepare_full_gguf", return_value=0) as prepare):
                self.assertEqual(download_models.main(), 0)
                source = prepare.call_args.args[0]
                self.assertEqual(source, configured_full_gguf(model))
                self.assertTrue(source.cohere)
                self.assertEqual(source.size, size)
                self.assertRegex(source.url, rf"/{model}-GGUF/resolve/[a-f0-9]{{40}}/.*-{quant}\.gguf$")
                self.assertRegex(source.sha256, r"^[a-f0-9]{64}$")
                self.assertEqual(source.runtime_version, "0.8.60")
                self.assertEqual(source.runtime_path.parent.name, "crispasr-0.8.60-cuda")
                paths.add(source.model_path)
        self.assertEqual(len(paths), 2)
        for variant in ("cpu", "cpu-legacy", "cuda"):
            _, asset = download_models._crisp_asset(variant, "0.8.60")
            self.assertNotEqual(asset.target_dir, crisp_runtime_path(variant).parent)
            self.assertIn("/v0.8.60/", asset.url)
            self.assertEqual(len(asset.required_files), len(asset.required_sha256))
            self.assertIn("THIRD_PARTY_NOTICES.txt", [file.name for file in asset.required_files])
        self.assertIn("libggml.so.1", [file.name for file in asset.required_files])

    def test_cuda_uses_separately_pinned_release_and_cache(self):
        self.assertEqual(full_gguf_backend({}), "cpu")
        self.assertEqual(full_gguf_backend({BACKEND_ENV: " CUDA "}), "cuda")
        with self.assertRaisesRegex(ValueError, "conflicts with CPU-only"):
            full_gguf_backend({BACKEND_ENV: "cuda", "CAPSWRITER_INFERENCE_HARDWARE": " CPU "})
        with self.assertRaisesRegex(ValueError, BACKEND_ENV):
            full_gguf_backend({BACKEND_ENV: "auto"})
        with patch.dict(os.environ, {BACKEND_ENV: "cuda"}):
            self.assertEqual(crisp_runtime_variant(), "cuda")
            root, asset = download_models._crisp_asset("cuda")
            self.assertEqual(asset.target_dir, crisp_runtime_path().parent)
            self.assertNotEqual(asset.target_dir, crisp_runtime_path("cpu").parent)
        self.assertTrue(asset.url.endswith(f"/{root}.tar.gz"))
        self.assertEqual(asset.archive_size, 226607438)
        self.assertEqual(asset.sha256, "e731f76acf13303a18c4dd9939b1c63f97700621fcc1c0741d03f971938b02e1")
        self.assertIn("libggml-cuda.so", [file.name for file in asset.required_files])
        self.assertEqual(len(asset.required_files), len(asset.required_sha256))

    def test_cpu_runtime_checks_every_visible_cpu(self):
        with patch("fork_server.qwen_override.sys.platform", "linux"), patch.object(
            Path, "read_text", return_value="flags : avx2 fma f16c\nflags : avx2 fma f16c\n",
        ):
            self.assertEqual(crisp_runtime_variant(), "cpu")
            self.assertEqual(crisp_runtime_variant(cohere=True), "cpu-legacy")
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
        self.assertEqual(
            q4.url,
            "https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF"
            "/resolve/f508fc4f7fcc0b582631f0fb7fb616a47d86f927/musci-asr-qwen-1019-q4_k-imatrix.gguf",
        )
        self.assertEqual(q4.sha256, "9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb")
        self.assertEqual(q4.size, 1_607_208_832)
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
    def setUp(self):
        # Exercise the Linux x86-64 bootstrap with miniature assets even on
        # other POSIX development hosts; the native binary is never launched.
        for patcher in (patch.object(download_models.sys, "platform", "linux"),
                        patch.object(download_models.platform, "machine", return_value="x86_64")):
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)

    def test_runtime_extraction_accepts_arbitrary_member_order_and_rejects_missing_files(self):
        def archive_with(files):
            output = io.BytesIO()
            with tarfile.open(fileobj=output, mode="w:gz") as archive:
                for name, data in files:
                    member = tarfile.TarInfo(f"bundle/{name}")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            output.seek(0)
            return output

        source = {"crispasr": b"binary", "libggml-cuda.so": b"gpu"}
        _, asset = download_models._crisp_asset("cuda")
        output = Path("staging")
        output.mkdir()
        with patch.object(asset, "required_files", [Path(name) for name in source]), patch.object(
            asset, "required_sizes", list(map(len, source.values())),
        ):
            download_models._extract_crisp_runtime(
                archive_with(reversed(source.items())), output, root="bundle", asset=asset,
            )
            for name, data in source.items():
                self.assertEqual((output / name).read_bytes(), data)
            other = Path("incomplete")
            other.mkdir()
            with self.assertRaisesRegex(ValueError, "Missing.*libggml-cuda.so"):
                download_models._extract_crisp_runtime(
                    archive_with([("crispasr", b"binary")]), other, root="bundle", asset=asset,
                )

    def test_valid_local_gguf_replaces_official_weights_and_restarts_offline(self):
        content = b"GGUF\x03\0\0\0" + b"x" * 16
        env = {SOURCE_ENV: "local", SHA256_ENV: hashlib.sha256(content).hexdigest()}
        local_path = configured_qwen_override(env).model_path
        asset, = download_models.ASSETS["qwen_asr"]
        asset.target_dir.mkdir(parents=True)
        for weight in asset.required_files:
            weight.write_bytes(b"old weights")
        local_path.write_bytes(content)
        original_inode = local_path.stat().st_ino
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(download_models, "_crisp_ready", return_value=True),
            patch.object(download_models, "_download", side_effect=AssertionError("unexpected download")),
        ):
            self.assertEqual(download_models.main(), 0)
            for weight in asset.required_files:
                self.assertFalse(weight.exists(), weight)
            self.assertEqual(download_models.main(), 0)
            self.assertEqual(local_path.read_bytes(), content)
            self.assertEqual(local_path.stat().st_ino, original_inode)

    def test_missing_or_invalid_local_source_leaves_existing_checkpoint_intact(self):
        source = configured_qwen_override({SOURCE_ENV: "local"})
        asset, = download_models.ASSETS["qwen_asr"]
        asset.target_dir.mkdir(parents=True)
        for weight in asset.required_files:
            weight.write_bytes(weight.name.encode())
        content = b"GGUF\x03\0\0\0" + b"y" * 16
        external = Path("operator-copy.gguf").resolve()
        external.write_bytes(content)
        with (
            patch.dict(os.environ, {SOURCE_ENV: "local"}, clear=True),
            patch.object(download_models, "_crisp_ready", return_value=True),
            patch.object(download_models, "_download", side_effect=AssertionError("unexpected download")),
        ):
            for case in ("missing", "bad-digest", "symlink"):
                with self.subTest(case=case):
                    source.model_path.unlink(missing_ok=True)
                    digest = hashlib.sha256(content).hexdigest()
                    if case == "bad-digest":
                        source.model_path.write_bytes(content)
                        digest = "0" * 64
                    elif case == "symlink":
                        source.model_path.symlink_to(external)
                    with patch.dict(os.environ, {SHA256_ENV: digest}):
                        self.assertEqual(download_models.main(), 1)
                    for weight in asset.required_files:
                        self.assertEqual(weight.read_bytes(), weight.name.encode())
                    self.assertEqual(external.read_bytes(), content)

    def test_park_local_before_official_download_and_restore_after_official_repair(self):
        local_path = configured_qwen_override({SOURCE_ENV: "local"}).model_path
        local_path.parent.mkdir(parents=True)
        content = b"GGUF\x03\0\0\0" + b"\0" * 16
        local_path.write_bytes(content)
        parked = Path("model-imports/custom.gguf")
        parked.parent.mkdir()

        asset, = download_models.ASSETS["qwen_asr"]
        files = {file: file.name.encode() for file in asset.required_files}
        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w") as archive:
            for file, data in files.items():
                archive.writestr(str(file.relative_to(local_path.parent)), data)
        archive_bytes = archive_buffer.getvalue()

        def serve_official(url, **kwargs):
            self.assertEqual(url, asset.url)
            self.assertFalse(local_path.exists())
            self.assertEqual(parked.read_bytes(), content)
            response = io.BytesIO(archive_bytes)
            response.headers = {"Content-Length": str(len(archive_bytes))}
            return response

        with (
            patch.dict(os.environ, {"CAPSWRITER_MODEL_TYPE": "qwen_asr"}, clear=True),
            patch.object(asset, "sha256", hashlib.sha256(archive_bytes).hexdigest()),
            patch.object(asset, "archive_size", len(archive_bytes)),
            patch.object(asset, "required_sizes", [len(data) for data in files.values()]),
            patch.object(asset, "required_sha256", [hashlib.sha256(data).hexdigest() for data in files.values()]),
            patch("docker.server.local_checkpoint._imports_are_persistent", return_value=True),
            patch.object(download_models, "_crisp_ready", return_value=True),
            patch.object(download_models, "_prepare_llama_binaries", return_value=0),
            patch.object(download_models.urllib.request, "urlopen", side_effect=serve_official),
        ):
            self.assertEqual(download_models.main(), 0)
            next(iter(files)).write_bytes(b"corrupted")
            self.assertEqual(download_models.main(), 0)
            self.assertTrue(asset.is_ready())
            with (
                patch.dict(os.environ, {SOURCE_ENV: "local"}),
                patch.object(download_models, "_download", side_effect=AssertionError("unexpected download")),
            ):
                with patch.dict(os.environ, {SHA256_ENV: "0" * 64}):
                    self.assertEqual(download_models.main(), 1)
                self.assertTrue(asset.is_ready())
                self.assertFalse(local_path.exists())
                self.assertEqual(parked.read_bytes(), content)
                self.assertEqual(download_models.main(), 0)
                self.assertEqual(local_path.read_bytes(), content)
                for weight in asset.required_files:
                    self.assertFalse(weight.exists(), weight)

    def test_local_start_recovers_old_installer_backup_before_and_after_promotion(self):
        local = configured_qwen_override({SOURCE_ENV: "local"})
        parent = local.model_path.parent
        backup = download_models._model_backup_path(parent)
        content = b"GGUF\x03\0\0\0" + b"u" * 16
        with (
            patch.dict(os.environ, {SOURCE_ENV: "local"}, clear=True),
            patch.object(download_models, "_crisp_ready", return_value=True),
            patch.object(download_models, "_download", side_effect=AssertionError("unexpected download")),
        ):
            for current_parent_exists in (False, True):
                with self.subTest(current_parent_exists=current_parent_exists):
                    backup.mkdir(parents=True)
                    (backup / local.model_path.name).write_bytes(content)
                    if current_parent_exists:
                        parent.mkdir(exist_ok=True)
                    self.assertEqual(download_models.main(), 0)
                    self.assertEqual(local.model_path.read_bytes(), content)
                    local.model_path.unlink()

    def test_parking_requires_a_mount_and_preserves_conflicting_import(self):
        from docker.server import local_checkpoint

        live = Path("models/Qwen3-ASR/custom.gguf")
        parked = Path("model-imports/custom.gguf")
        live.parent.mkdir(parents=True)
        parked.parent.mkdir()
        live_content = b"GGUF\x03\0\0\0" + b"a" * 16
        other_content = b"GGUF\x03\0\0\0" + b"b" * 16
        live.write_bytes(live_content)
        with self.assertRaises((OSError, RuntimeError, ValueError)):
            local_checkpoint.reconcile_local_checkpoint(selected_local=False)
        self.assertEqual(live.read_bytes(), live_content)
        self.assertFalse(parked.exists())

        parked.write_bytes(other_content)
        with (
            patch.object(local_checkpoint, "_imports_are_persistent", return_value=True),
            self.assertRaises((OSError, RuntimeError, ValueError)),
        ):
            local_checkpoint.reconcile_local_checkpoint(selected_local=False)
        self.assertEqual(live.read_bytes(), live_content)
        self.assertEqual(parked.read_bytes(), other_content)

    def test_interrupted_parking_can_retry_without_losing_source(self):
        from docker.server import local_checkpoint

        live = Path("models/Qwen3-ASR/custom.gguf")
        parked = Path("model-imports/custom.gguf")
        live.parent.mkdir(parents=True)
        parked.parent.mkdir()
        content = b"GGUF\x03\0\0\0" + b"c" * 16
        live.write_bytes(content)

        def disk_full(source, destination, *args, **kwargs):
            destination.write(source.read(8))
            raise OSError("out of disk space")

        with patch.object(local_checkpoint, "_imports_are_persistent", return_value=True):
            with (
                patch.object(local_checkpoint.shutil, "copyfileobj", side_effect=disk_full),
                self.assertRaises(OSError),
            ):
                local_checkpoint.reconcile_local_checkpoint(selected_local=False)
            self.assertFalse(parked.exists())
            self.assertEqual(live.read_bytes(), content)
            local_checkpoint.reconcile_local_checkpoint(selected_local=False)
            self.assertEqual(list(parked.parent.iterdir()), [parked])
            self.assertEqual(parked.read_bytes(), content)
            self.assertFalse(live.exists())

    def test_bad_download_retry_and_offline_restart_use_verified_source(self):
        content = b"GGUF\x03\0\0\0" + b"q" * 16
        url = "https://example.org/qwen.gguf"
        env = {SOURCE_ENV: url, SHA256_ENV: hashlib.sha256(content).hexdigest()}
        source = configured_qwen_override(env)
        responses = [io.BytesIO(content[:-1] + b"!"), io.BytesIO(content)]
        for response in responses:
            response.headers = {"Content-Length": str(len(content))}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(download_models, "_crisp_ready", return_value=True),
            patch.object(download_models.urllib.request, "urlopen", side_effect=responses) as http,
        ):
            self.assertEqual(download_models.main(), 1)
            self.assertFalse(source.cache_dir.exists())
            self.assertEqual(download_models.main(), 0)
            self.assertEqual(source.model_path.read_bytes(), content)
            self.assertEqual([call.args[0] for call in http.call_args_list], [url, url])
            with patch.object(download_models, "_model_bootstrap_lock", side_effect=AssertionError("warm cache mutated")):
                self.assertEqual(download_models.main(), 0)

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
        }, clear=True), patch.object(download_models, "_prepare_full_gguf", return_value=0) as prepare, patch.object(
            download_models, "_runtime_assets_ready",
        ) as default_assets:
            self.assertEqual(download_models.main(), 0)
        self.assertEqual(prepare.call_args.args[0], configured_qwen_override({SOURCE_ENV: "musci-q4_k"}))
        default_assets.assert_not_called()
