"""Exercise model switches through the same bootstrap entry point as the container."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from docker.server import download_models
from fork_server import qwen_override


def digest(data):
    return hashlib.sha256(data).hexdigest()


@unittest.skipUnless(hasattr(os, "pread") and hasattr(os, "O_NOFOLLOW"), "Linux model volume")
class SingleModelVolumeTest(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        workspace = resources.enter_context(tempfile.TemporaryDirectory())
        resources.callback(os.chdir, Path.cwd())
        os.chdir(workspace)

        self.files = {}
        self.responses = {}
        self.urls = {}
        self.flags = {}
        for name in ("fun_asr_nano", "qwen_asr"):
            asset, = download_models.ASSETS[name]
            contents = {path: path.name.encode() for path in asset.required_files}
            raw = io.BytesIO()
            with zipfile.ZipFile(raw, "w") as archive:
                for path, data in contents.items():
                    member = Path(asset.archive_subdir or "") / path.relative_to(asset.target_dir)
                    archive.writestr(str(member), data)
            payload = raw.getvalue()
            resources.enter_context(patch.multiple(
                asset, archive_size=len(payload), sha256=digest(payload),
                required_sizes=[len(data) for data in contents.values()],
                required_sha256=[digest(data) for data in contents.values()],
            ))
            self.files[name] = contents
            self.urls[name] = asset.url
            self.responses[asset.url] = payload
            self.flags[name] = {"CAPSWRITER_MODEL_TYPE": name}

        aliases = {}
        for name in ("musci-q4_k", "musci-q8_0", "custom"):
            payload = b"GGUF\x03\0\0\0" + name.encode().ljust(16, b"\0")
            url = f"https://models.example/{name}.gguf"
            aliases[name] = (url, digest(payload), len(payload))
            self.responses[url] = payload
            self.urls[name] = url
        resources.enter_context(patch.dict(qwen_override._MUSCI_MODELS, {
            name: values for name, values in aliases.items() if name != "custom"
        }))
        for name, (url, sha256, _) in aliases.items():
            flags = {qwen_override.SOURCE_ENV: name}
            if name == "custom":
                flags = {qwen_override.SOURCE_ENV: url, qwen_override.SHA256_ENV: sha256}
            path = qwen_override.configured_qwen_override(flags).model_path
            self.files[name] = {path: self.responses[url]}
            self.flags[name] = flags

        # The native runtime is independent of the selected recognizer. Only its
        # availability and the network are stubbed; model verification and I/O are real.
        resources.enter_context(patch.object(download_models, "_llama_binaries_ready", return_value=True))
        resources.enter_context(patch.object(download_models, "_prepare_llama_binaries", return_value=0))
        resources.enter_context(patch.object(download_models, "_crisp_ready", return_value=True))
        resources.enter_context(patch.object(download_models.sys, "platform", "linux"))
        resources.enter_context(patch.object(download_models.platform, "machine", return_value="x86_64"))
        self.http = resources.enter_context(patch.object(
            download_models.urllib.request, "urlopen", side_effect=self.serve,
        ))

    def serve(self, url, *, timeout):
        payload = self.responses[url]
        response = io.BytesIO(payload)
        response.headers = {"Content-Length": str(len(payload))}
        return response

    def start(self, name):
        with patch.dict(os.environ, self.flags[name], clear=True):
            return download_models.main()

    def assert_only_weights(self, selection):
        for name, files in self.files.items():
            for path, content in files.items():
                if selection == name:
                    self.assertEqual(path.read_bytes(), content)
                else:
                    self.assertFalse(path.exists(), f"Found unselected weights at {path}")
        for name in ("qwen_asr", "fun_asr_nano"):
            asset, = download_models.ASSETS[name]
            self.assertFalse(asset.archive_path.exists(), f"Found model archive at {asset.archive_path}")

    @patch.dict(qwen_override._COHERE_STANDARD_CHECKPOINTS)
    def test_switch_removes_old_weights_before_first_request_and_reuses_warm_selection(self):
        cohere = ("q8_0", "q6_k", "q4_k", "cohere-transcribe-2.0-nano")
        for name in cohere:
            payload = b"GGUF\x03\0\0\0" + name.encode().ljust(16, b"\0")
            url = f"https://models.example/{name}.gguf"
            source = qwen_override.FullGGUFCheckpoint(url, digest(payload), len(payload), cohere=True)
            self.files[name] = {source.model_path: payload}
            if name == qwen_override.COHERE_NANO:
                nano = patch.object(qwen_override, "_COHERE_NANO_CHECKPOINT", source)
                nano.start()
                self.addCleanup(nano.stop)
                self.flags[name] = {"CAPSWRITER_MODEL_TYPE": name}
            else:
                qwen_override._COHERE_STANDARD_CHECKPOINTS[name] = source
                self.flags[name] = {"CAPSWRITER_MODEL_TYPE": qwen_override.COHERE_STANDARD,
                                    qwen_override.COHERE_QUANTIZATION_ENV: name}
            self.flags[name][qwen_override.SOURCE_ENV] = "musci-q8_0"
            self.urls[name] = url
            self.responses[url] = payload
        for name in ("qwen_asr", "fun_asr_nano", "musci-q4_k", "musci-q8_0", "custom", *cohere, "q8_0", "qwen_asr"):
            with self.subTest(selection=name):
                def serve_after_eviction(url, *, timeout):
                    self.assert_only_weights(None)
                    return self.serve(url, timeout=timeout)

                self.http.reset_mock()
                self.http.side_effect = serve_after_eviction
                self.assertEqual(self.start(name), 0)
                self.assert_only_weights(name)
                self.assertEqual([call.args[0] for call in self.http.call_args_list], [self.urls[name]])

                before = {path: path.stat() for path in self.files[name]}
                self.http.side_effect = AssertionError("warm start used the network")
                self.assertEqual(self.start(name), 0)
                for path, stat in before.items():
                    self.assertEqual((path.stat().st_ino, path.stat().st_mtime_ns),
                                     (stat.st_ino, stat.st_mtime_ns))

    def test_warm_upgrade_removes_legacy_weights_and_preserves_unrelated_assets(self):
        self.assertEqual(self.start("musci-q4_k"), 0)
        override_file, = self.files["musci-q4_k"]
        shutil.copytree(override_file.parent, "legacy-download")
        self.assertEqual(self.start("qwen_asr"), 0)

        # Recreate a volume written by versions that retained all selections.
        shutil.copytree("legacy-download", override_file.parent, dirs_exist_ok=True)
        fun, = download_models.ASSETS["fun_asr_nano"]
        for path, data in self.files["fun_asr_nano"].items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        fun.archive_path.parent.mkdir(parents=True, exist_ok=True)
        fun.archive_path.write_bytes(self.responses[fun.url])
        protected = (
            Path("models/operator-notes.txt"),
            Path("models/Fun-ASR-Nano/operator-notes.txt"),
            Path("models/Qwen3-ForcedAligner/aligner.gguf"),
            qwen_override.crisp_runtime_path("cuda"),
        )
        for path in protected:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep")
        self.http.side_effect = AssertionError("verified selected model was downloaded again")
        self.assertEqual(self.start("qwen_asr"), 0)
        self.assert_only_weights("qwen_asr")
        for path in protected:
            self.assertEqual(path.read_bytes(), b"keep")

    def test_directory_named_like_inactive_weights_survives_cleanup(self):
        full_gguf, = self.files["musci-q4_k"]
        official = next(iter(self.files["fun_asr_nano"]))
        for reserved in (full_gguf, official):
            reserved.mkdir(parents=True)
            (reserved / "my-notes.txt").write_bytes(b"keep")

        # A path can also change type between inventory and removal.
        with self.assertRaises(IsADirectoryError):
            download_models.remove_model_path(full_gguf)
        self.assertEqual(self.start("qwen_asr"), 0)
        with patch.object(download_models, "_model_bootstrap_lock",
                          side_effect=AssertionError("read-only warm start mutated")):
            self.assertEqual(self.start("qwen_asr"), 0)
        for reserved in (full_gguf, official):
            self.assertEqual((reserved / "my-notes.txt").read_bytes(), b"keep")

    def test_operator_notes_inside_checkpoints_survive_switch_and_reinstall(self):
        official, = download_models.ASSETS["qwen_asr"]
        inactive_file, = self.files["musci-q4_k"]
        retired = Path("models/Paraformer/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx")
        notes = (
            official.target_dir / "my-notes.txt",
            official.target_dir / "notes/session.txt",
            inactive_file.parent / "my-notes.txt",
            retired / "my-notes.txt",
        )
        self.assertEqual(self.start("qwen_asr"), 0)
        for path in notes:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep")
        retired_weight = retired / "model.onnx"
        retired_weight.write_bytes(b"old")

        for name in ("musci-q4_k", "qwen_asr"):
            self.assertEqual(self.start(name), 0)
            self.assert_only_weights(name)
            self.assertFalse(retired_weight.exists())
            for path in notes:
                self.assertEqual(path.read_bytes(), b"keep")
            with patch.object(download_models, "_model_bootstrap_lock", side_effect=AssertionError("warm write")):
                self.assertEqual(self.start(name), 0)

    def test_upgrade_removes_retired_and_interrupted_downloads_before_install(self):
        stale = (
            Path("models/SenseVoice-Small/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.onnx"),
            Path("models/Paraformer/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx/model.onnx"),
            Path("models/.downloads/Qwen3-ASR-1.7B.zip"),
            Path("models/.downloads/Qwen3-ASR-1.7B.zip.part"),
            Path("models/.Qwen3-ASR.capswriter-backup/Qwen3-ASR-1.7B/qwen3_asr_llm.gguf"),
            Path("models/.Qwen3-ASR.capswriter-staging-abcd/Qwen3-ASR-1.7B/qwen3_asr_llm.gguf"),
        )
        for path in stale:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"old")
        notes = Path("models/Paraformer/operator-notes.txt")
        notes.write_bytes(b"keep")

        def serve_after_eviction(url, *, timeout):
            self.assertEqual([path for path in stale if path.exists()], [])
            return self.serve(url, timeout=timeout)

        self.http.side_effect = serve_after_eviction
        self.assertEqual(self.start("musci-q8_0"), 0)
        self.assert_only_weights("musci-q8_0")
        self.assertEqual(notes.read_bytes(), b"keep")

    def test_failed_switch_leaves_no_old_weights_and_retry_downloads_selected_model(self):
        self.assertEqual(self.start("musci-q8_0"), 0)
        self.http.side_effect = TimeoutError("interrupted")
        self.assertEqual(self.start("qwen_asr"), 1)
        self.assert_only_weights(None)
        self.assertFalse(list(Path("models").rglob("*.part")))
        self.http.side_effect = self.serve
        self.assertEqual(self.start("qwen_asr"), 0)
        self.assert_only_weights("qwen_asr")

    def test_valid_official_backup_recovers_without_download_or_loss_of_operator_notes(self):
        self.assertEqual(self.start("qwen_asr"), 0)
        official, = download_models.ASSETS["qwen_asr"]
        checkpoint = official.target_dir
        first = official.required_files[0]
        inode = first.stat().st_ino
        backup = checkpoint.with_name(f".{checkpoint.name}.capswriter-backup")
        checkpoint.rename(backup)
        saved = backup / "old-notes.txt"
        saved.write_bytes(b"archived")
        checkpoint.mkdir()
        active_notes = checkpoint / "new-notes.txt"
        active_notes.write_bytes(b"active")
        first.write_bytes(b"interrupted")

        self.http.side_effect = AssertionError("a verified backup is available")
        self.assertEqual(self.start("qwen_asr"), 0)
        self.assert_only_weights("qwen_asr")
        self.assertEqual(first.stat().st_ino, inode)
        self.assertEqual(saved.read_bytes(), b"archived")
        self.assertEqual(active_notes.read_bytes(), b"active")
        for path in official.required_files:
            self.assertFalse((backup / path.relative_to(checkpoint)).exists())

    def test_switch_to_a_mirror_with_the_same_digest_reuses_verified_bytes_offline(self):
        self.assertEqual(self.start("custom"), 0)
        old_path, = self.files["custom"]
        inode = old_path.stat().st_ino
        flags = {**self.flags["custom"], qwen_override.SOURCE_ENV: "https://mirror.example/new-name.gguf"}
        self.http.side_effect = AssertionError("mirror already matches verified local bytes")
        with patch.dict(os.environ, flags, clear=True):
            self.assertEqual(download_models.main(), 0)
            self.assertEqual(download_models.main(), 0)
        path = qwen_override.configured_qwen_override(flags).model_path
        self.assertEqual(path.read_bytes(), self.responses[self.urls["custom"]])
        self.assertEqual(path.stat().st_ino, inode)
        self.assertEqual(list(qwen_override.CACHE_ROOT.rglob("*.gguf")), [path])

    def test_musci_preset_reuses_offline_hub_download_that_had_no_explicit_digest(self):
        name = "musci-q4_k"
        url = "https://huggingface.co/community/model/resolve/verified-revision/audio.gguf"
        payload = self.responses[self.urls[name]]
        self.responses[url] = payload
        with patch.dict(qwen_override._MUSCI_MODELS, {name: (url, digest(payload), len(payload))}):
            # The prior release keyed a direct Hub download by URL and an empty
            # digest, then recorded the digest from the publisher in its marker.
            old_cache = qwen_override.CACHE_ROOT / digest(f"{url}\n".encode())
            old_cache.mkdir(parents=True)
            old_path = old_cache / "model.gguf"
            old_path.write_bytes(payload)
            marker = {"url": url, "sha256": digest(payload), "size": len(payload)}
            (old_cache / ".capswriter-qwen-override.json").write_text(json.dumps(marker))
            inode = old_path.stat().st_ino
            self.http.side_effect = AssertionError("preset matched a verified Hub download")
            with patch.object(download_models, "_hugging_face_digest", side_effect=AssertionError("unexpected HEAD")):
                self.assertEqual(self.start(name), 0)
                self.assertEqual(self.start(name), 0)
            path = qwen_override.configured_qwen_override(self.flags[name]).model_path
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(list(qwen_override.CACHE_ROOT.rglob("*.gguf")), [path])

    def test_active_local_gguf_with_matching_preset_checksum_switches_offline(self):
        name = "musci-q8_0"
        payload = self.responses[self.urls[name]]
        local = qwen_override.LOCAL_MODEL_PATH
        local.parent.mkdir(parents=True)
        local.write_bytes(payload)
        parked = Path("model-imports/custom.gguf")
        parked.parent.mkdir()
        self.http.side_effect = AssertionError("the selected weights are already present")
        with patch("docker.server.local_checkpoint._imports_are_persistent", return_value=True):
            self.assertEqual(self.start(name), 0)
            self.assertFalse(local.exists())
            self.assertEqual(parked.read_bytes(), payload)
            self.assert_only_weights(name)
            self.assertEqual(self.start(name), 0)

    def test_markerless_legacy_cache_reuses_only_digest_verified_bytes(self):
        name = "musci-q4_k"
        model, = self.files[name]
        model.parent.mkdir(parents=True)
        payload = self.responses[self.urls[name]]
        model.write_bytes(payload)
        inode = model.stat().st_ino
        self.http.side_effect = AssertionError("already verified against pinned SHA")
        self.assertEqual(self.start(name), 0)
        self.assertEqual(model.stat().st_ino, inode)
        self.assert_only_weights(name)
        (model.parent / ".capswriter-qwen-override.json").unlink()
        model.write_bytes(payload[:-1] + b"!")
        self.http.side_effect = self.serve
        self.assertEqual(self.start(name), 0)
        self.assertEqual([request.args[0] for request in self.http.call_args_list], [self.urls[name]])
        self.assert_only_weights(name)

    def test_optional_runtime_archive_cleanup_preserves_operator_downloads(self):
        name = "qwen_asr"
        self.assertEqual(self.start(name), 0)
        llama = download_models.LLAMA_CPP_ASSETS["cpu"].archive_path
        _, crisp = download_models._crisp_asset("cuda")
        partial = crisp.archive_path.with_name(crisp.name + ".part")
        notes = llama.parent / "operator-package.zip"
        for path in (llama, partial, notes):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"keep me until selected for cleanup")
        self.http.side_effect = AssertionError("the selected model is ready")
        self.assertEqual(self.start(name), 0)
        self.assertTrue(llama.is_file())
        self.assertTrue(partial.is_file())
        with patch.dict(os.environ, {**self.flags[name], "CAPSWRITER_REMOVE_MODEL_ARCHIVES": "true"}, clear=True):
            self.assertEqual(download_models.main(), 0)
        self.assertFalse(llama.exists())
        self.assertFalse(partial.exists())
        self.assertEqual(notes.read_bytes(), b"keep me until selected for cleanup")
        self.assert_only_weights(name)

    def test_cleanup_unlinks_symlinked_checkpoint_without_following_it(self):
        outside = Path("operator-archive").resolve()
        outside.mkdir()
        saved = outside / "private.gguf"
        saved.write_bytes(b"stored outside this volume")
        fun, = download_models.ASSETS["fun_asr_nano"]
        fun.target_dir.parent.mkdir(parents=True)
        fun.target_dir.symlink_to(outside, target_is_directory=True)

        self.assertEqual(self.start("qwen_asr"), 0)
        self.assertFalse(fun.target_dir.is_symlink())
        self.assertEqual(saved.read_bytes(), b"stored outside this volume")

    def test_symlinked_cache_parent_fails_before_download_and_leaves_contents_intact(self):
        outside = Path("operator-archive").resolve()
        stored = outside / ("a" * 64) / "model.gguf"
        stored.parent.mkdir(parents=True)
        stored.write_bytes(b"stored outside this volume")
        qwen_override.CACHE_ROOT.parent.mkdir()
        qwen_override.CACHE_ROOT.symlink_to(outside, target_is_directory=True)

        self.assertEqual(self.start("qwen_asr"), 1)
        self.http.assert_not_called()
        self.assertEqual(stored.read_bytes(), b"stored outside this volume")

    def test_simultaneous_switches_to_same_selection_download_once(self):
        self.assertEqual(self.start("qwen_asr"), 0)
        first_request = threading.Event()
        second_waiting = threading.Event()
        release = threading.Event()
        try_lock = download_models._try_lock_bootstrap_file

        def observe_lock(fd):
            locked = try_lock(fd)
            if not locked:
                second_waiting.set()
            return locked

        def wait_for_other_start(url, *, timeout):
            first_request.set()
            self.assertTrue(release.wait(10))
            return self.serve(url, timeout=timeout)

        self.http.reset_mock()
        self.http.side_effect = wait_for_other_start
        with (patch.dict(os.environ, self.flags["musci-q8_0"], clear=True),
              patch.object(download_models, "_try_lock_bootstrap_file", side_effect=observe_lock),
              ThreadPoolExecutor(max_workers=2) as pool):
            first = pool.submit(download_models.main)
            try:
                self.assertTrue(first_request.wait(10))
                second = pool.submit(download_models.main)
                self.assertTrue(second_waiting.wait(10))
            finally:
                release.set()
            self.assertEqual([first.result(10), second.result(10)], [0, 0])
        self.assertEqual([call.args[0] for call in self.http.call_args_list], [self.urls["musci-q8_0"]])
        self.assert_only_weights("musci-q8_0")
