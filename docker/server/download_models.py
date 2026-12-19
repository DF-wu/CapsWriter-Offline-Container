import errno
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterator, List

ROOT_DIR = Path(__file__).resolve().parents[2]
if ROOT_DIR.as_posix() not in sys.path:
    sys.path.insert(0, ROOT_DIR.as_posix())

from docker.server.asset_files import (
    _open_directory_nofollow,
    _open_regular_file_at,
    _secure_open_flags,
    _stable_stat_signature,
)
from config_server import ModelPaths, ServerConfig
from docker.server.local_checkpoint import (
    local_checkpoint_needs_reconciliation,
    local_checkpoint_source,
    reconcile_local_checkpoint,
)
from docker.server.model_volume import (
    official_checkpoint_paths,
    override_checkpoint_paths,
    remove_model_path,
    require_model_volume_path,
    stale_model_paths,
)
from fork_server.llama_backend import tesla_p4_optimization_enabled
from fork_server.model_policy import COHERE_STANDARD, SUPPORTED_MODEL_TYPES, require_supported_model
from fork_server.cohere import cohere_options
from fork_server.runtime_limits import parse_cohere_final_seconds
from fork_server.qwen_override import (
    CRISP_VERSION,
    COHERE_CRISP_VERSION,
    LOCAL_MODEL_PATH,
    MAX_MODEL_BYTES,
    MODEL_FILENAME,
    FullGGUFCheckpoint,
    configured_full_gguf,
    crisp_runtime_path,
    crisp_runtime_variant,
    full_gguf_decode_options,
)

DEFAULT_DOWNLOAD_TIMEOUT_SECONDS = 60.0
MODEL_BOOTSTRAP_LOCK_TIMEOUT_ENV = "CAPSWRITER_MODEL_BOOTSTRAP_LOCK_TIMEOUT"
DEFAULT_MODEL_BOOTSTRAP_LOCK_TIMEOUT_SECONDS = 1800.0
MAX_MODEL_BOOTSTRAP_LOCK_TIMEOUT_SECONDS = 86400.0
MODEL_BOOTSTRAP_LOCK_NAME = ".capswriter-bootstrap.lock"
MODEL_BOOTSTRAP_LOCK_POLL_SECONDS = 0.1
DOWNLOAD_BLOCK_SIZE = 1024 * 1024
MAX_LLAMA_ARCHIVE_MEMBERS = 2048
MAX_LLAMA_ARCHIVE_MEMBER_BYTES = 512 * 1024 * 1024
MAX_LLAMA_ARCHIVE_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024
MAX_MODEL_ARCHIVE_MEMBERS = 4096
MAX_MODEL_ARCHIVE_MEMBER_BYTES = 4 * 1024 * 1024 * 1024
MAX_MODEL_ARCHIVE_EXTRACTED_BYTES = 8 * 1024 * 1024 * 1024
MODEL_READY_MARKER = ".capswriter-model-ready.json"
MODEL_READY_MARKER_SCHEMA = 2
MAX_MODEL_READY_MARKER_BYTES = 64 * 1024
LLAMA_READY_MARKER = ".capswriter-llama-ready.json"
LLAMA_READY_MARKER_SCHEMA = 2
MAX_LLAMA_READY_MARKER_BYTES = 256 * 1024
_MISSING_MARKER = object()

_CRISP_CPU_LIBRARIES = {
    "libgfortran.so.5": (3041224, "1f88b664f788e688d0999b6ef01a0e92afdf2bcfe9955ff0d34447ce86b54624"),
    "libquadmath.so.0": (293488, "aae16e635cf513d7cb1a809b26d7b544a05b44558da271ccc4def7240a295bd4"),
    "libgomp.so.1": (317376, "4427bcbbc6faac6eaa4e8906ea4668e1615c9cfdff442549a8f5b49c3639217f"),
    "libopenblas.so.0": (38433296, "a8bd40c188fa20362bc1d5728a21370211c5203ddb7d689ebffe8aae0c57eb0a"),
    "libc2pa_c.so": (22118968, "903a9d66ac448ef488e3129a5e41807fe849c9d0384623c8881bb7223b683ba8"),
}

# The CUDA release loads ggml plugins dynamically, including a CPU plugin
# selected for the host's instruction set.
_CRISP_CUDA_LIBRARIES = {
    "libc2pa_c.so": (22118992, "8ac6b5e0e2099027f6174e0da237a2f410f01960738a75a059756940512a42a7"),
    "libcrispasr.so.1": (27969824, "83f75db996c91fd4105eca7fd3d8e7016de04a9142d4459eee3fb150ad1de48a"),
    "libgfortran.so.5": (3041240, "489cd322d8de0e6c24339a3d2a3f70e6f96b8ac7243cab45f778bd94321746bb"),
    "libggml-base.so.0": (983832, "42d108eada98386db7aa1520851b7c273e4604aeec0c8b95e96568cc1f801991"),
    "libggml-cpu-alderlake.so": (1442288, "e8417fdb75f24a7b21750e5970342239ccad2de50c7205c214663e6ebd5c99c1"),
    "libggml-cpu-cannonlake.so": (1587576, "b247e97aa5155fdbd7c57ba0836c3e6dc4018c649fad7196aaa74b77978e3100"),
    "libggml-cpu-cascadelake.so": (1599568, "b63f24ba79fd5ee9187738f1e0afe326f4687d8a838285ad6372204db9b42dff"),
    "libggml-cpu-cooperlake.so": (1599640, "b1f43d896772079961a4454de89f09ebf01b16f8b5a0bade65563771da69b0cd"),
    "libggml-cpu-haswell.so": (1446384, "921d4d668db13682e6b2b8409e45657a0f30d05b6e34db442e6d1ca7f755a15f"),
    "libggml-cpu-icelake.so": (1599568, "bc20e3a04695ba997d46521fcd7fe6fcdd65b7f01cbaac7548a589e3c796f5af"),
    "libggml-cpu-ivybridge.so": (1373816, "18fcbd5a908d83dff9f29f4de9518c8951ff47a840ecd804cee8c81f04c4ca71"),
    "libggml-cpu-piledriver.so": (1369728, "c90e016d64e2e2983cff7a625b06ec26a3c76a2038edaabc0fca2afd61d72967"),
    "libggml-cpu-sandybridge.so": (1360416, "d7209d74a793a91939fd6366a8dc6f9c278a4aefd8c424c1a8e922ab16a2f7d2"),
    "libggml-cpu-sapphirerapids.so": (1865864, "26fc71e7b7965ed65b8b490c1a3a94ef413d4f6853a86f037cfd618b6c612875"),
    "libggml-cpu-skylakex.so": (1587576, "13d38f5ac87a61ed9e13f0f618f030715a25e197a885497bdd30f0c531054b60"),
    "libggml-cpu-sse42.so": (964008, "da0c05291dea3aba03d4e8f3c2281a8065ae9b33cb26c36b63c7c0b7fc445080"),
    "libggml-cpu-x64.so": (960088, "44d868c2c1efb71bc7a76e3cba16e5412799481ca051a93acfe7d24d401fc5c5"),
    "libggml-cpu-zen4.so": (1599640, "0bccc797d93c0dab36c4055ba61c60b2efb045bfad5c871cc10c4ee3f00b4d3a"),
    "libggml-cuda.so": (208869904, "bb8768f20af95a2f909fc6d9d2204a25616ba9ecab985792ac942ae7be183971"),
    "libggml.so.0": (55184, "3c3475e977a31c7a3e595982413392e79b47240212bac6fe77845b8d98abee4e"),
    "libgomp.so.1": (317400, "6614be17eb88703ed9cb912926a6fbe04a92ffd13bb3777ca6bd3dd4ad72c351"),
    "libopenblas.so.0": (38433320, "ed784f384be7a0e865d79901ca7ef6692a129e13148ae2e618471be77d5f26d5"),
    "libquadmath.so.0": (293504, "d0602793b236634a6b3fad159e1b29f7604b8922eef88d924dd875496a73cd77"),
}

_CRISP_LICENSE_FILES = {
    "LICENSE": (1184, "aa918fb53ff1948e12cdae8136e045210fb6db222a1f6f0c14bad48e6de2100e"),
    "THIRD_PARTY_NOTICES.txt": (53350, "57ce6c4c433489e76ed9e85b425a1f085a2e3d126d628dc60f9e4d4303b18ae0"),
}
QWEN_OVERRIDE_MARKER = ".capswriter-qwen-override.json"

# Pinned archive, executable and library manifests for CrispASR v0.8.55.
_CRISP_RELEASE = {
    "cpu": (
        "crispasr-linux-x86_64",
        45184598, "93fae68ebd8d22e705447ce01d4953003628ec6b42fddf446ea6892a9c6899ed",
        33090400, "1c218ab76bf4687e286b2e7225eb653d7d82fc30cd46729c4ebeee8ba0a49f36",
        _CRISP_CPU_LIBRARIES,
    ),
    "cpu-legacy": (
        "crispasr-linux-x86_64-cpu-legacy",
        44860230, "2842be2d72131124b984ab2fbefaec0dca4c73f89b67bf5d55cd5e34d8a3d8e4",
        32585200, "922d2ff6413e9f8e31ad4adb4bad1aa370eca24a776f1a44245c36fe85ef69b7",
        _CRISP_CPU_LIBRARIES,
    ),
    "cuda": (
        "crispasr-linux-x86_64-cuda",
        226607438, "e731f76acf13303a18c4dd9939b1c63f97700621fcc1c0741d03f971938b02e1",
        5215344, "44510761289c7ce26d970b2860764acc437a631926384e03107e1810e65ff18c",
        _CRISP_CUDA_LIBRARIES,
    ),
}


# v0.8.60 uses a different ggml ABI. Keep the two CUDA bundles independent.
_COHERE_CUDA_LIBRARIES = {
    "libc2pa_c.so": (22118992, "8ac6b5e0e2099027f6174e0da237a2f410f01960738a75a059756940512a42a7"),
    "libcrispasr.so.1": (28653088, "1b6d2e5b269551a3e0f295e94da61da3714d633fffcac42ccb809ff93641339e"),
    "libgfortran.so.5": (3041240, "489cd322d8de0e6c24339a3d2a3f70e6f96b8ac7243cab45f778bd94321746bb"),
    "libggml-base.so.1": (980128, "aa33261afc6faa86050e73e6d9673ff6a8dfe8ca4b8ba292df7150e35c6a35a0"),
    "libggml-cpu-alderlake.so": (1499120, "3f6d556b503fe7b64e8d734fce1d71c9450789fb953c3737186d33e2c4212ed6"),
    "libggml-cpu-cannonlake.so": (1658032, "58c1c6c1de8f32de8a9610caa9e463a724fede9d2ee5dd4ab7f091ac2e4da3d3"),
    "libggml-cpu-cascadelake.so": (1674120, "3e0c47f423d951600615533797c633e138c6b2bb3836abddcecad44842df8bcf"),
    "libggml-cpu-cooperlake.so": (1670096, "a0d2c4a93f7faeec7c5e1a1add8e9555ba5bba1325567c1303e7fc774902bc14"),
    "libggml-cpu-haswell.so": (1499120, "c6311e1c856a8b5937d0a0b45b84a65ce4ec6f5d8f787143e455401dc3c6756a"),
    "libggml-cpu-icelake.so": (1674120, "9d58e78e4a01e049f1922011bd390b92a22dda3057ad5e4f54a346cff68b7b8f"),
    "libggml-cpu-ivybridge.so": (1434768, "a37ea519c02fc81c2fd46baf37eb31991058a12cad8b2b711b613b48774b9fe5"),
    "libggml-cpu-piledriver.so": (1430672, "cf728b0a07f8bb31ffb49695d043434647980c0a31ccad272c2c73716d3b0f6f"),
    "libggml-cpu-sandybridge.so": (1404048, "160319e79b21432fc73abfbcb3077e4a2293b2727f618ccc7242f9f457fcc7c9"),
    "libggml-cpu-sapphirerapids.so": (1940424, "b0be82fcac43d8184da62d443d8433e4049be4a536d53c0e2ae947d39e435295"),
    "libggml-cpu-skylakex.so": (1658032, "dc6c4b89297915069aff2385c9acfee58f06fd582f9ade529a3f247be51bf8bb"),
    "libggml-cpu-sse42.so": (1015832, "8ebb0278a180bbbbe4ee06b76dac4118f928dc86396fde21d2710f2a4947c2ce"),
    "libggml-cpu-x64.so": (1015952, "ecab23b962a7c4a896212fbf8a11d342d0f54036d48600febed33fa65f135ed0"),
    "libggml-cpu-zen4.so": (1670096, "9ce6171758228006d3ec6482d7b9704af047a77ebb4308a20285f6fdc1d481ac"),
    "libggml-cuda.so": (261313312, "55d9bb85d705e7b0cbcc9e28c92cfce81f87c503e2b1841c29fbce0754d5c513"),
    "libggml.so.1": (51040, "743dd5bf799a6f46ae08eea888563a2ff8fd14fe2658b4f9d7c63fe51ab4e3ab"),
    "libgomp.so.1": (317400, "6614be17eb88703ed9cb912926a6fbe04a92ffd13bb3777ca6bd3dd4ad72c351"),
    "libopenblas.so.0": (38433320, "ed784f384be7a0e865d79901ca7ef6692a129e13148ae2e618471be77d5f26d5"),
    "libquadmath.so.0": (293504, "d0602793b236634a6b3fad159e1b29f7604b8922eef88d924dd875496a73cd77"),
}
_CRISP_RELEASES = {
    CRISP_VERSION: _CRISP_RELEASE,
    COHERE_CRISP_VERSION: {
        "cpu": (
            "crispasr-linux-x86_64",
            45880356, "f1b5c0d8908a40c2ac7671c1bd8cdae185edd303148fecbd167bd8cefdc874ef",
            33958192, "2721f04fbf72ee5c65fdbaa441e6a1e826fc31a93fd3bf424e8adea80a1e9294",
            _CRISP_CPU_LIBRARIES,
        ),
        "cpu-legacy": (
            "crispasr-linux-x86_64-cpu-legacy",
            45558563, "3252becb573053075e387b482414136e27f3f500e09c3e6ce559f500155f01f9",
            33451896, "8f70786a398d8cec754e0d452de07590fbe3bbad8d60c09827f4d4ca09cc3630",
            _CRISP_CPU_LIBRARIES,
        ),
        "cuda": (
            "crispasr-linux-x86_64-cuda",
            277406397, "097030d4781f25529171ba2fdc4602a54d5dffd131b54b0a52fd20513643a93d",
            5301720, "4f402a908771e092938c47c3c698a44ab058c48fc694a4fbca12c502be29d5a6",
            _COHERE_CUDA_LIBRARIES,
        ),
    },
}


def _regular_file_manifest_from_descriptor(
    descriptor: int,
) -> dict[str, int | str] | None:
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
        return None
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, DOWNLOAD_BLOCK_SIZE, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    after = os.fstat(descriptor)
    if _stable_stat_signature(before) != _stable_stat_signature(after):
        return None
    if offset != before.st_size:
        return None
    return {"size": before.st_size, "sha256": digest.hexdigest()}


def _regular_file_manifest_at(
    root_descriptor: int,
    relative_path: Path,
) -> dict[str, int | str] | None:
    try:
        descriptor = _open_regular_file_at(root_descriptor, relative_path)
    except (OSError, ValueError):
        return None
    try:
        return _regular_file_manifest_from_descriptor(descriptor)
    finally:
        os.close(descriptor)


def _read_bounded_json_marker_at(
    root_descriptor: int,
    marker_name: str,
    max_bytes: int,
) -> object:
    """Read bounded JSON from one stable, non-symlinked marker inode."""

    try:
        descriptor = _open_regular_file_at(root_descriptor, Path(marker_name))
    except FileNotFoundError:
        return _MISSING_MARKER
    except (OSError, ValueError):
        return None
    try:
        try:
            before = os.fstat(descriptor)
            if (
                before.st_nlink != 1
                or before.st_size <= 0
                or before.st_size > max_bytes
            ):
                return None
            chunks = []
            remaining = max_bytes + 1
            while remaining > 0:
                chunk = os.read(descriptor, min(DOWNLOAD_BLOCK_SIZE, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            payload_bytes = b"".join(chunks)
            after = os.fstat(descriptor)
        except OSError:
            return None
        if _stable_stat_signature(before) != _stable_stat_signature(after):
            return None
        if len(payload_bytes) != before.st_size or len(payload_bytes) > max_bytes:
            return None
        try:
            return json.loads(payload_bytes.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return None
    finally:
        os.close(descriptor)


class Asset:
    def __init__(
        self,
        name: str,
        url: str,
        sha256: str,
        target_dir: Path,
        required_files: List[Path],
        required_sizes: List[int] | None = None,
        required_sha256: List[str] | None = None,
        archive_size: int | None = None,
        archive_subdir: str | None = None,
    ):
        self.name = name
        self.url = url
        self.sha256 = sha256
        self.target_dir = target_dir
        self.required_files = required_files
        if required_sizes is not None and len(required_sizes) != len(required_files):
            raise ValueError("required_sizes must match required_files")
        self.required_sizes = required_sizes
        if required_sha256 is not None and len(required_sha256) != len(required_files):
            raise ValueError("required_sha256 must match required_files")
        if required_sha256 is not None:
            normalized_hashes = [digest.strip().lower() for digest in required_sha256]
            if any(
                len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                for digest in normalized_hashes
            ):
                raise ValueError("required_sha256 entries must be 64 lowercase hex digits")
            self.required_sha256 = normalized_hashes
        else:
            self.required_sha256 = None
        if archive_size is not None and archive_size <= 0:
            raise ValueError("archive_size must be > 0")
        self.archive_size = archive_size
        self.archive_subdir = archive_subdir

    @property
    def archive_path(self) -> Path:
        return Path("models") / ".downloads" / self.name

    @property
    def ready_marker_path(self) -> Path:
        return self.target_dir / MODEL_READY_MARKER

    def required_relative_paths(self) -> List[Path]:
        relative_paths = []
        for required_path in self.required_files:
            try:
                relative_path = required_path.relative_to(self.target_dir)
            except ValueError as exc:
                raise ValueError(
                    f"模型必需文件不在目标目录中: {required_path}"
                ) from exc
            if not relative_path.parts or ".." in relative_path.parts:
                raise ValueError(f"模型必需文件路径不安全: {required_path}")
            relative_paths.append(relative_path)
        return relative_paths

    def artifact_manifest(
        self,
        root: Path | None = None,
    ) -> dict[str, dict[str, int | str]] | None:
        artifact_root = self.target_dir if root is None else root
        try:
            root_descriptor = _open_directory_nofollow(artifact_root)
        except (OSError, ValueError):
            return None
        try:
            return self._artifact_manifest_at(root_descriptor)
        finally:
            os.close(root_descriptor)

    def _artifact_manifest_at(
        self,
        root_descriptor: int,
    ) -> dict[str, dict[str, int | str]] | None:
        manifest: dict[str, dict[str, int | str]] = {}
        for index, relative_path in enumerate(self.required_relative_paths()):
            file_manifest = _regular_file_manifest_at(root_descriptor, relative_path)
            if file_manifest is None:
                return None
            if (
                self.required_sizes is not None
                and file_manifest["size"] != self.required_sizes[index]
            ):
                return None
            if (
                self.required_sha256 is not None
                and file_manifest["sha256"] != self.required_sha256[index]
            ):
                return None
            manifest[relative_path.as_posix()] = file_manifest
        return manifest

    def marker_payload(
        self,
        manifest: dict[str, dict[str, int | str]],
    ) -> dict[str, object]:
        return {
            "schema": MODEL_READY_MARKER_SCHEMA,
            "archive": self.name,
            "archive_sha256": self.sha256,
            "artifacts": manifest,
        }

    def is_ready_at(self, root: Path, *, allow_legacy: bool) -> bool:
        try:
            root_descriptor = _open_directory_nofollow(root)
        except (OSError, ValueError):
            return False
        try:
            manifest = self._artifact_manifest_at(root_descriptor)
            if manifest is None:
                return False
            payload = _read_bounded_json_marker_at(
                root_descriptor,
                MODEL_READY_MARKER,
                MAX_MODEL_READY_MARKER_BYTES,
            )
        finally:
            os.close(root_descriptor)

        if payload is _MISSING_MARKER:
            # Existing installations predate the marker. Preserve compatibility
            # while still rejecting missing, empty, non-regular, and symlinked
            # artifacts. Every installation created by this version is marked.
            return (
                allow_legacy
                and self.required_sizes is not None
                and self.required_sha256 is not None
            )
        return payload == self.marker_payload(manifest)

    def is_ready(self) -> bool:
        return self.is_ready_at(self.target_dir, allow_legacy=True)


def _crisp_asset(variant: str, version: str = CRISP_VERSION):
    archive_root, archive_size, digest, executable_size, executable_digest, libraries = _CRISP_RELEASES[version][variant]
    runtime_path = crisp_runtime_path(variant, version=version)
    required = {"crispasr": (executable_size, executable_digest), **libraries, **_CRISP_LICENSE_FILES}
    return archive_root, Asset(
        name=f"crispasr-{version}-{variant}.tar.gz",
        url=f"https://github.com/CrispStrobe/CrispASR/releases/download/v{version}/{archive_root}.tar.gz",
        sha256=digest,
        archive_size=archive_size,
        target_dir=runtime_path.parent,
        required_files=[runtime_path.parent / name for name in required],
        required_sizes=[size for size, _ in required.values()],
        required_sha256=[sha256 for _, sha256 in required.values()],
    )


# 分離式模型資產。完整 GGUF 由 configured_full_gguf 選擇。
# 兩者皆為 GGUF 後端, 自帶標點 (EngineCapabilities.PUNC), 因此不需額外的 punct 模型。
# 上游 release page: https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/models
SUPPORTED_MODELS = SUPPORTED_MODEL_TYPES

ASSETS = {
    "fun_asr_nano": [
        Asset(
            # upstream Fun-ASR-Nano-GGUF.zip (fp16 ONNX + q5_k GGUF, 2026-05-08 release)
            name="Fun-ASR-Nano-GGUF.zip",
            url="https://github.com/HaujetZhao/CapsWriter-Offline/releases/download/models/Fun-ASR-Nano-GGUF.zip",
            sha256="26a557923aedc44f1a3033d0a9b9c7b13cbb551f57fb9fd4b15a67bb4b57f998",
            target_dir=ModelPaths.fun_asr_nano_gguf_dir,
            archive_subdir="Fun-ASR-Nano-GGUF",
            required_files=[
                ModelPaths.fun_asr_nano_gguf_encoder_adaptor,
                ModelPaths.fun_asr_nano_gguf_ctc,
                ModelPaths.fun_asr_nano_gguf_llm_decode,
                ModelPaths.fun_asr_nano_gguf_token,
            ],
            required_sizes=[464131509, 78185816, 444414752, 1000331],
            required_sha256=[
                "ce21db255c94a25d740485c0144efc7eec496c7845ecf02df5cb3afc4c974d27",
                "433390b8bc7b1607c09e15ef898e387770c028684a186cb80eb6a9e3a6f70f40",
                "95f1ac301ff554de352fb272a442575f177c5f83ae376a9417924ece0443f4ba",
                "1c3670431c8b35557515148ad476fc0d61e33f7deb04964bdb56e35ae12e05d1",
            ],
            archive_size=834231292,
        )
    ],
    "qwen_asr": [
        Asset(
            # upstream Qwen3-ASR-1.7B-q5_k.zip (2026-05-08 release).
            # Only replace the official checkpoint directory. Its parent also
            # holds the operator's local Qwen3-ASR/custom.gguf.
            name="Qwen3-ASR-1.7B-q5_k.zip",
            url="https://github.com/HaujetZhao/CapsWriter-Offline/releases/download/models/Qwen3-ASR-1.7B-q5_k.zip",
            sha256="f40040fe62a5ef0c09f8699fdbcb30f18bb8ae2bcd515ed4954e1f62b8b0e88f",
            target_dir=ModelPaths.qwen3_asr_gguf_dir,
            archive_subdir="Qwen3-ASR-1.7B",
            required_files=[
                ModelPaths.qwen3_asr_gguf_encoder_frontend,
                ModelPaths.qwen3_asr_gguf_encoder_backend,
                ModelPaths.qwen3_asr_gguf_llm_decode,
            ],
            required_sizes=[24063978, 611276553, 1471800896],
            required_sha256=[
                "fc288ba9a0ca732251b33628c803cd5188d3dd77a2cd7336f0f0fd37969ed4cd",
                "4b0b1e34e8393f29222006aae0719283b0ff28b61f289b6ff8377b3ddbda27e3",
                "89e198470f41d487ab5b6b8a36a35400b3b1534451c4499236983050fe9193e5",
            ],
            archive_size=1951570656,
        )
    ],
}

LLAMA_CPP_ASSETS = {
    "cpu": Asset(
        name="llama-b7798-bin-ubuntu-x64.tar.gz",
        url="https://github.com/ggml-org/llama.cpp/releases/download/b7798/llama-b7798-bin-ubuntu-x64.tar.gz",
        sha256="13e0fbbb2e1a3379ec5ed84ee9fe230f7d0c1dedbfc1b769424f0adc37f616b8",
        # 此欄位對 llama assets 是 sentinel; 實際解壓目錄請看 LLAMA_TARGET_DIRS
        target_dir=Path("core") / "server" / "engines" / "qwen_asr_gguf" / "inference" / "bin",
        required_files=[],
        archive_size=23594688,
    ),
    "vulkan": Asset(
        name="llama-b7798-bin-ubuntu-vulkan-x64.tar.gz",
        url="https://github.com/ggml-org/llama.cpp/releases/download/b7798/llama-b7798-bin-ubuntu-vulkan-x64.tar.gz",
        sha256="5a4ee2db7e6f9d5c0a04741f79437b433e63862d72a962466b9f28f09f7ffff9",
        # 此欄位對 llama assets 是 sentinel; 實際解壓目錄請看 LLAMA_TARGET_DIRS
        target_dir=Path("core") / "server" / "engines" / "qwen_asr_gguf" / "inference" / "bin",
        required_files=[],
        archive_size=40413592,
    ),
}

LLAMA_TARGET_DIRS = [
    Path("core") / "server" / "engines" / "llama" / "bin",
    Path("core") / "server" / "engines" / "qwen_asr_gguf" / "inference" / "bin",
    Path("core") / "server" / "engines" / "fun_asr_gguf" / "inference" / "bin",
    Path("core") / "server" / "engines" / "force_aligner_gguf" / "inference" / "bin",
]

LLAMA_REQUIRED_CPU_LIBRARIES = [
    # ctypes loads the unversioned names directly.
    "libggml.so",
    "libggml-base.so",
    "libllama.so",
    "libggml-cpu.so",
    # llama.cpp Linux builds also link against these SONAME files at runtime.
    "libggml.so.0",
    "libggml-base.so.0",
]
LLAMA_REQUIRED_VULKAN_LIBRARIES = [
    "libggml-vulkan.so",
]

# Post-extraction manifests for the official ggml-org/llama.cpp b7798 Linux
# archives. Derived on 2026-07-17 by downloading each GitHub release asset,
# verifying the archive size/SHA-256 above, resolving every in-archive SONAME
# link to regular bytes exactly as _extract_llama_binaries does, and hashing the
# final flat target directory (including the synthesized libggml-cpu.so=x64).
_LLAMA_B7798_CPU_MANIFEST: dict[str, dict[str, int | str]] = {
    "libggml-base.so": {"size": 738176, "sha256": "f4a7bc5a7dbe1a25dc9e846776c67a2f51ac8e7588ff5355432200baa9ff840e"},
    "libggml-base.so.0": {"size": 738176, "sha256": "f4a7bc5a7dbe1a25dc9e846776c67a2f51ac8e7588ff5355432200baa9ff840e"},
    "libggml-base.so.0.9.5": {"size": 738176, "sha256": "f4a7bc5a7dbe1a25dc9e846776c67a2f51ac8e7588ff5355432200baa9ff840e"},
    "libggml-cpu-alderlake.so": {"size": 975752, "sha256": "c6db8e77eb4cc454f57494100d36fe501195faccd3c8d461c54d3194f636abd9"},
    "libggml-cpu-cannonlake.so": {"size": 1104352, "sha256": "0263f11307d37385061fafa3fec1a86101cddd35ec2418678e2c84c3623a0722"},
    "libggml-cpu-cascadelake.so": {"size": 1104352, "sha256": "27d695b280e9e8413a7d12a53efe7c23657a33045bba31d89d3d7401e7457410"},
    "libggml-cpu-cooperlake.so": {"size": 1104424, "sha256": "563f3814f70d4ded67ee8d987c01a57aca2a269f1202163e883cfe271d4af340"},
    "libggml-cpu-haswell.so": {"size": 975752, "sha256": "01df77d9e28f33eb2f1188c9859f98e13026cc82891415b1b7797846fcd6ec97"},
    "libggml-cpu-icelake.so": {"size": 1104352, "sha256": "aa4063fcaefef6b01b22fc9e3cf5dd84d5de493a8b4c1bd02f8ad6e1b1085013"},
    "libggml-cpu-ivybridge.so": {"size": 929280, "sha256": "d40b33608be0f8214432d19ae535cc4cf25816fb3ba4192fe5f3c01832f24a4f"},
    "libggml-cpu-piledriver.so": {"size": 925184, "sha256": "578e75efa05c937912250cf2a220f2fb63ba54390d6969e88120001220bf139a"},
    "libggml-cpu-sandybridge.so": {"size": 915872, "sha256": "86e643556939db7e2e25f42d86dc7496021e8fb99f720ce124a55d97f60a4e9a"},
    "libggml-cpu-sapphirerapids.so": {"size": 1371680, "sha256": "d72f844f9b67141491a91a92df7c8b99938c1612a7d35624c5716be5e3195e0f"},
    "libggml-cpu-skylakex.so": {"size": 1104352, "sha256": "03de97d65f981390a9900ab22f193b79279d034fdade51944c2b5b4dec3b298e"},
    "libggml-cpu-sse42.so": {"size": 720808, "sha256": "247db23db17967ff6e1dce408f5641541caf75b804588f7ab190d920b6525776"},
    "libggml-cpu-x64.so": {"size": 716848, "sha256": "b4719931bcfa58fbb0a478da82a809a8c37e80553aea7572ec5fdeff9a1d3ad8"},
    "libggml-cpu-zen4.so": {"size": 1104424, "sha256": "7bb6b2b89cc21be27a8d038f3987c9868238698ed23262ba01c96c1e261918b2"},
    "libggml-cpu.so": {"size": 716848, "sha256": "b4719931bcfa58fbb0a478da82a809a8c37e80553aea7572ec5fdeff9a1d3ad8"},
    "libggml-rpc.so": {"size": 131392, "sha256": "1aa499332c04e3d43a1d6489d387a17aaf2898ff53708fc9a25c5ba54729f72e"},
    "libggml.so": {"size": 54800, "sha256": "29b2c60c1d8dc5582fbbfbbdb15dd5982b38f49c60fc4c22bdb61f5222b9ae2e"},
    "libggml.so.0": {"size": 54800, "sha256": "29b2c60c1d8dc5582fbbfbbdb15dd5982b38f49c60fc4c22bdb61f5222b9ae2e"},
    "libggml.so.0.9.5": {"size": 54800, "sha256": "29b2c60c1d8dc5582fbbfbbdb15dd5982b38f49c60fc4c22bdb61f5222b9ae2e"},
    "libllama.so": {"size": 3095928, "sha256": "bbe4fd0f99a5062bac8e585192047f82399988e9e24d993a19fdd113454828ec"},
    "libllama.so.0": {"size": 3095928, "sha256": "bbe4fd0f99a5062bac8e585192047f82399988e9e24d993a19fdd113454828ec"},
    "libllama.so.0.0.7798": {"size": 3095928, "sha256": "bbe4fd0f99a5062bac8e585192047f82399988e9e24d993a19fdd113454828ec"},
    "libmtmd.so": {"size": 914680, "sha256": "e0840a54d15f1ea19e66a311ab76a04478fb31fe0562553b54839864114bf703"},
    "libmtmd.so.0": {"size": 914680, "sha256": "e0840a54d15f1ea19e66a311ab76a04478fb31fe0562553b54839864114bf703"},
    "libmtmd.so.0.0.7798": {"size": 914680, "sha256": "e0840a54d15f1ea19e66a311ab76a04478fb31fe0562553b54839864114bf703"},
}
LLAMA_CPP_OFFICIAL_MANIFESTS: dict[
    str,
    dict[str, dict[str, int | str]],
] = {
    "cpu": dict(_LLAMA_B7798_CPU_MANIFEST),
    "vulkan": {
        **_LLAMA_B7798_CPU_MANIFEST,
        "libggml-vulkan.so": {
            "size": 56414152,
            "sha256": "0826ad3bfa43c30209cf155edb226dab776d98befce72a7df89f4055b61a541d",
        },
    },
}


def _register_bundled_cuda(
    manifest_path: Path = Path("/opt/capswriter/llama-cuda/runtime.json"),
) -> None:
    """Register the root-owned image artifact; normal archive/library checks apply."""
    if (not tesla_p4_optimization_enabled()
            or os.getenv("CAPSWRITER_LLAMA_BACKEND", "cpu").strip().lower() != "cuda"
            or not manifest_path.exists()):
        return
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (metadata["source_commit"] != "c301172f660a1fe0b42023da990bf7385d69adb4"
            or metadata["cuda_architectures"] != "61"):
        raise ValueError("Unsupported bundled CUDA runtime source/architecture")
    archive = manifest_path.parent / "llama-b7798-cuda-sm61.tar.gz"
    manifest = metadata["libraries"]
    if any(name not in manifest for name in _llama_required_names("cuda")):
        raise ValueError("Incomplete bundled CUDA runtime")
    LLAMA_CPP_ASSETS["cuda"] = Asset(
        name=archive.name, url=archive.resolve().as_uri(),
        sha256=metadata["archive_sha256"], archive_size=metadata["archive_size"],
        target_dir=LLAMA_TARGET_DIRS[0], required_files=[],
    )
    LLAMA_CPP_OFFICIAL_MANIFESTS["cuda"] = manifest


def _download_timeout_seconds() -> float:
    value = os.getenv("CAPSWRITER_MODEL_DOWNLOAD_TIMEOUT", "").strip()
    if not value:
        return DEFAULT_DOWNLOAD_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except ValueError as exc:
        raise ValueError("CAPSWRITER_MODEL_DOWNLOAD_TIMEOUT must be a number") from exc
    if not math.isfinite(timeout):
        raise ValueError("CAPSWRITER_MODEL_DOWNLOAD_TIMEOUT must be > 0")
    if timeout <= 0:
        raise ValueError("CAPSWRITER_MODEL_DOWNLOAD_TIMEOUT must be > 0")
    return timeout


def _bootstrap_lock_timeout_seconds() -> float:
    value = os.getenv(MODEL_BOOTSTRAP_LOCK_TIMEOUT_ENV, "").strip()
    if not value:
        return DEFAULT_MODEL_BOOTSTRAP_LOCK_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except ValueError as exc:
        raise ValueError(
            f"{MODEL_BOOTSTRAP_LOCK_TIMEOUT_ENV} must be a number"
        ) from exc
    if (
        not math.isfinite(timeout)
        or timeout <= 0
        or timeout > MAX_MODEL_BOOTSTRAP_LOCK_TIMEOUT_SECONDS
    ):
        raise ValueError(
            f"{MODEL_BOOTSTRAP_LOCK_TIMEOUT_ENV} must be > 0 and <= "
            f"{MAX_MODEL_BOOTSTRAP_LOCK_TIMEOUT_SECONDS:g}"
        )
    return timeout


def _open_secure_bootstrap_lock(models_root: Path) -> int:
    """Open one same-filesystem lock without following a planted link."""

    try:
        root_stat = models_root.lstat()
    except FileNotFoundError:
        models_root.mkdir(mode=0o755, parents=True, exist_ok=True)
        root_stat = models_root.lstat()
    if not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError(f"模型根目录必须是真实目录: {models_root}")

    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise RuntimeError("secure model bootstrap locking requires O_NOFOLLOW")
    flags = os.O_CREAT | os.O_RDWR | nofollow
    flags |= getattr(os, "O_CLOEXEC", 0)
    lock_path = models_root / MODEL_BOOTSTRAP_LOCK_NAME
    descriptor = os.open(lock_path, flags, 0o600)
    try:
        handle_stat = os.fstat(descriptor)
        path_stat = lock_path.lstat()
        if (
            not stat.S_ISREG(handle_stat.st_mode)
            or handle_stat.st_nlink != 1
            or handle_stat.st_dev != path_stat.st_dev
            or handle_stat.st_ino != path_stat.st_ino
        ):
            raise ValueError(f"模型 bootstrap lock 不是安全的普通文件: {lock_path}")
        effective_uid = getattr(os, "geteuid", lambda: 0)()
        if effective_uid != 0 and handle_stat.st_uid != effective_uid:
            raise PermissionError(
                f"模型 bootstrap lock 不属于当前用户: {lock_path}"
            )
        if handle_stat.st_mode & 0o022:
            raise PermissionError(
                f"模型 bootstrap lock 不得允许 group/other 写入: {lock_path}"
            )
        os.fchmod(descriptor, 0o600)
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _try_lock_bootstrap_file(descriptor: int) -> bool:
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return False
        raise


def _unlock_bootstrap_file(descriptor: int) -> None:
    import fcntl

    fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def _model_bootstrap_lock(
    timeout_seconds: float,
    *,
    models_root: Path = Path("models"),
) -> Iterator[None]:
    """Serialize mutations across containers sharing one model volume."""

    descriptor = _open_secure_bootstrap_lock(models_root)
    acquired = False
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            if _try_lock_bootstrap_file(descriptor):
                acquired = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "等待模型 bootstrap lock 超时 "
                    f"({timeout_seconds:g}s): "
                    f"{models_root / MODEL_BOOTSTRAP_LOCK_NAME}"
                )
            time.sleep(min(MODEL_BOOTSTRAP_LOCK_POLL_SECONDS, remaining))
        yield
    finally:
        try:
            if acquired:
                _unlock_bootstrap_file(descriptor)
        finally:
            os.close(descriptor)


def _download(
    url: str,
    destination: Path,
    *,
    timeout: float | None = None,
    max_bytes: int | None = None,
    expected_bytes: int | None = None,
) -> None:
    if not destination.name or destination.name in {".", ".."}:
        raise ValueError(f"下载目标文件名不安全: {destination}")
    parent_descriptor = _open_directory_nofollow(destination.parent, create=True)
    partial_name = f"{destination.name}.part"
    try:
        try:
            # unlinkat removes the directory entry itself and never follows a
            # stale or dangling partial symlink.
            os.unlink(partial_name, dir_fd=parent_descriptor)
        except FileNotFoundError:
            pass
        except IsADirectoryError as exc:
            raise ValueError(f"下载暂存路径不得为目录: {partial_name}") from exc

        def _report(downloaded: int, total_size: int) -> None:
            if total_size <= 0:
                return
            percent = min(downloaded, total_size) * 100 / total_size
            print(f"\r下载中 {destination.name}: {percent:5.1f}%", end="", flush=True)

        effective_timeout = _download_timeout_seconds() if timeout is None else timeout
        try:
            with urllib.request.urlopen(url, timeout=effective_timeout) as response:
                total_header = response.headers.get("Content-Length", "")
                total_size = int(total_header) if total_header.isdigit() else 0
                if max_bytes is not None and total_size > max_bytes:
                    raise ValueError(
                        f"下载大小超过上限: {total_size} > {max_bytes} bytes"
                    )
                if expected_bytes is not None and total_size not in {0, expected_bytes}:
                    raise ValueError(
                        f"下载大小与固定资产不符: {total_size} != {expected_bytes} bytes"
                    )
                output_flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | _secure_open_flags()
                )
                output_descriptor = os.open(
                    partial_name,
                    output_flags,
                    0o600,
                    dir_fd=parent_descriptor,
                )
                downloaded = 0
                with os.fdopen(output_descriptor, "wb") as output:
                    while True:
                        chunk = response.read(DOWNLOAD_BLOCK_SIZE)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if max_bytes is not None and downloaded > max_bytes:
                            raise ValueError(
                                "下载大小超过上限: "
                                f"{downloaded} > {max_bytes} bytes"
                            )
                        output.write(chunk)
                        _report(downloaded, total_size)
                if expected_bytes is not None and downloaded != expected_bytes:
                    raise ValueError(
                        "下载大小与固定资产不符: "
                        f"{downloaded} != {expected_bytes} bytes"
                    )
            os.replace(
                partial_name,
                destination.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
        except Exception:
            try:
                os.unlink(partial_name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
            raise
    finally:
        os.close(parent_descriptor)
    print()


def _safe_archive_path(root: Path, member_name: str) -> Path:
    if not member_name.strip():
        raise ValueError("压缩包成员路径不安全: empty name")
    if "\\" in member_name:
        raise ValueError(f"压缩包成员路径不安全: {member_name!r}")
    member_path = PurePosixPath(member_name)
    if member_path.is_absolute() or any(part in {"", ".", ".."} for part in member_path.parts):
        raise ValueError(f"压缩包成员路径不安全: {member_name!r}")
    target = (root / Path(*member_path.parts)).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(f"压缩包成员路径越界: {member_name!r}")
    return target


def _extract(archive: Path | BinaryIO, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        members = zip_file.infolist()
        if len(members) > MAX_MODEL_ARCHIVE_MEMBERS:
            raise ValueError(
                "模型压缩包成员过多: "
                f"{len(members)} > {MAX_MODEL_ARCHIVE_MEMBERS}"
            )

        members_by_path: dict[tuple[str, ...], zipfile.ZipInfo] = {}
        extracted_bytes = 0
        for member in members:
            member_parts = _archive_member_parts(target_dir, member.filename)
            if not member_parts:
                if member.is_dir():
                    continue
                raise ValueError(f"压缩包成员路径不安全: {member.filename!r}")
            if member_parts in members_by_path:
                raise ValueError(f"压缩包成员路径重复: {member.filename!r}")
            if member.flag_bits & 0x1:
                raise ValueError(f"不支持加密的模型压缩包成员: {member.filename!r}")

            unix_mode = (member.external_attr >> 16) & 0xFFFF
            file_type = stat.S_IFMT(unix_mode)
            if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
                raise ValueError(f"压缩包成员类型不安全: {member.filename!r}")
            if member.is_dir():
                members_by_path[member_parts] = member
                continue
            if (
                member.file_size < 0
                or member.file_size > MAX_MODEL_ARCHIVE_MEMBER_BYTES
            ):
                raise ValueError(
                    f"模型压缩包成员过大: {member.filename!r} "
                    f"({member.file_size} bytes)"
                )
            extracted_bytes += member.file_size
            if extracted_bytes > MAX_MODEL_ARCHIVE_EXTRACTED_BYTES:
                raise ValueError(
                    "模型压缩包解压大小超过上限: "
                    f"{extracted_bytes} > {MAX_MODEL_ARCHIVE_EXTRACTED_BYTES}"
                )
            members_by_path[member_parts] = member

        # Manual extraction into a private staging directory avoids ZipFile's
        # platform-dependent handling of special members and never writes into
        # the live model directory.
        for member_parts, member in members_by_path.items():
            destination = target_dir.joinpath(*member_parts)
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(member, "r") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=DOWNLOAD_BLOCK_SIZE)
            if destination.stat().st_size != member.file_size:
                raise ValueError(f"模型压缩包成员大小不符: {member.filename!r}")


def _path_lexists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)


def _model_backup_path(target_dir: Path) -> Path:
    return target_dir.with_name(f".{target_dir.name}.capswriter-backup")


def _recover_legacy_qwen_directory() -> None:
    """Older installers swapped the whole Qwen3-ASR directory under the lock."""
    parent = LOCAL_MODEL_PATH.parent
    backup = _model_backup_path(parent)
    if not _path_lexists(backup):
        return
    backup_fd = _open_directory_nofollow(backup)
    try:
        if not _path_lexists(parent):
            require_model_volume_path(backup)
            require_model_volume_path(parent)
            os.replace(backup, parent)
        elif not _path_lexists(LOCAL_MODEL_PATH):
            # A crash after the old installer's second rename may leave the
            # operator's local model only in the backup. Preserve its inode.
            name = LOCAL_MODEL_PATH.name
            try:
                os.close(_open_regular_file_at(backup_fd, Path(name)))
            except FileNotFoundError:
                return
            require_model_volume_path(backup / name)
            require_model_volume_path(LOCAL_MODEL_PATH)
            parent_fd = _open_directory_nofollow(parent)
            try:
                os.link(name, name, src_dir_fd=backup_fd, dst_dir_fd=parent_fd,
                        follow_symlinks=False)
                os.unlink(name, dir_fd=backup_fd)
            finally:
                os.close(parent_fd)
    finally:
        os.close(backup_fd)


def _publish_checkpoint_files(source: Path, target: Path, relative_files: List[Path]) -> None:
    """Link verified bytes into the active directory without replacing operator files.

    The caller supplies the readiness marker last. Keeping the source intact
    until publication completes allows an interrupted restore to retry offline.
    """
    for relative in relative_files:
        require_model_volume_path(source / relative)
        require_model_volume_path(target / relative)
    for relative in relative_files:
        src = _open_directory_nofollow((source / relative).parent)
        try:
            dst = _open_directory_nofollow((target / relative).parent, create=True)
            try:
                if os.path.samestat(os.fstat(src), os.fstat(dst)):
                    raise ValueError(f"Checkpoint source and destination coincide: {target}")
                name = relative.name
                os.close(_open_regular_file_at(src, Path(name)))
                try:
                    os.unlink(name, dir_fd=dst)
                except FileNotFoundError:
                    pass
                os.link(name, name, src_dir_fd=src, dst_dir_fd=dst, follow_symlinks=False)
            finally:
                os.close(dst)
        finally:
            os.close(src)


def _recover_official_checkpoint(asset: Asset, backup: Path) -> None:
    if not _path_lexists(backup):
        return
    if not asset.is_ready() and asset.is_ready_at(backup, allow_legacy=True):
        if asset.target_dir.is_symlink():
            remove_model_path(asset.target_dir)
        files = asset.required_relative_paths()
        if _path_lexists(backup / MODEL_READY_MARKER):
            files.append(Path(MODEL_READY_MARKER))
        else:
            # Pre-marker backups are valid when their full manifests match.
            remove_model_path(asset.ready_marker_path)
        _publish_checkpoint_files(backup, asset.target_dir, files)
        print(f"已恢复上次中断的模型目录: {asset.target_dir}")
    for path in official_checkpoint_paths(asset, root=backup):
        remove_model_path(path)


def _recover_model_backup(asset: Asset) -> None:
    backup_path = _model_backup_path(asset.target_dir)
    if asset.archive_subdir:
        _recover_official_checkpoint(asset, backup_path)
        return
    if not _path_lexists(backup_path):
        return
    if not asset.is_ready() and asset.is_ready_at(backup_path, allow_legacy=True):
        remove_model_path(asset.target_dir, recursive=True)
        os.replace(backup_path, asset.target_dir)
        print(f"已恢复上次中断的模型目录: {asset.target_dir}")
        return
    remove_model_path(backup_path, recursive=True)


def _recover_legacy_checkpoint(asset: Asset) -> None:
    """Recover verified weights from before installers swapped only the checkpoint."""
    if not asset.archive_subdir:
        return
    family = asset.target_dir.parent
    backup_checkpoint = _model_backup_path(family) / asset.target_dir.name
    _recover_official_checkpoint(asset, backup_checkpoint)


def _write_model_ready_marker(
    asset: Asset,
    root: Path,
    manifest: dict[str, dict[str, int | str]],
) -> None:
    marker_path = root / MODEL_READY_MARKER
    payload = json.dumps(
        asset.marker_payload(manifest),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    marker_path.write_text(f"{payload}\n", encoding="utf-8")


def _promote_model_directory(staging_dir: Path, target_dir: Path) -> None:
    backup_path = _model_backup_path(target_dir)
    if _path_lexists(backup_path):
        _remove_path(backup_path)

    had_target = _path_lexists(target_dir)
    if had_target:
        os.replace(target_dir, backup_path)
    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if had_target and _path_lexists(backup_path) and not _path_lexists(target_dir):
            os.replace(backup_path, target_dir)
        raise
    if _path_lexists(backup_path):
        _remove_path(backup_path)


def _install_model_asset(asset: Asset, archive: Path | BinaryIO, *, extract=None) -> None:
    target_parent = asset.target_dir.parent
    os.close(_open_directory_nofollow(target_parent, create=True))
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{asset.target_dir.name}.capswriter-staging-",
            dir=target_parent,
        )
    )
    try:
        (extract or _extract)(archive, staging_dir)
        checkpoint = staging_dir / asset.archive_subdir if asset.archive_subdir else staging_dir
        manifest = asset.artifact_manifest(checkpoint)
        if manifest is None:
            raise FileNotFoundError(f"解压完成后仍缺少或损坏模型文件: {asset.name}")
        _write_model_ready_marker(asset, checkpoint, manifest)
        if not asset.is_ready_at(checkpoint, allow_legacy=False):
            raise ValueError(f"模型完成标记验证失败: {asset.name}")
        if asset.archive_subdir:
            _publish_checkpoint_files(
                checkpoint, asset.target_dir, [*asset.required_relative_paths(), Path(MODEL_READY_MARKER)]
            )
        else:
            _promote_model_directory(checkpoint, asset.target_dir)
    finally:
        if _path_lexists(staging_dir):
            _remove_path(staging_dir)


def _open_archive_descriptor(archive_path: Path) -> int | None:
    """Open an archive beneath nofollow-traversed parents, or return missing."""

    try:
        parent_descriptor = _open_directory_nofollow(archive_path.parent)
    except FileNotFoundError:
        return None
    try:
        try:
            entry_stat = os.stat(
                archive_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return None
        if stat.S_ISDIR(entry_stat.st_mode):
            raise ValueError(f"缓存压缩包不是普通文件: {archive_path}")
        if not stat.S_ISREG(entry_stat.st_mode):
            os.unlink(archive_path.name, dir_fd=parent_descriptor)
            return None
        return _open_regular_file_at(parent_descriptor, Path(archive_path.name))
    finally:
        os.close(parent_descriptor)


def _archive_descriptor_matches(asset: Asset, descriptor: int) -> bool:
    manifest = _regular_file_manifest_from_descriptor(descriptor)
    if manifest is None:
        return False
    return (
        (asset.archive_size is None or manifest["size"] == asset.archive_size)
        and manifest["sha256"] == asset.sha256
    )


def _unlink_archive_descriptor_path(
    archive_path: Path,
    descriptor: int,
) -> None:
    """Unlink only if the pathname still names the descriptor's inode."""

    parent_descriptor = _open_directory_nofollow(archive_path.parent)
    try:
        try:
            path_stat = os.stat(
                archive_path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return
        handle_stat = os.fstat(descriptor)
        if (
            path_stat.st_dev != handle_stat.st_dev
            or path_stat.st_ino != handle_stat.st_ino
        ):
            raise RuntimeError(f"压缩包路径在校验期间被替换: {archive_path}")
        os.unlink(archive_path.name, dir_fd=parent_descriptor)
    finally:
        os.close(parent_descriptor)


@contextmanager
def _ensure_verified_archive(
    asset: Asset,
) -> Iterator[tuple[str, BinaryIO]]:
    """Yield source and the same verified archive inode used for extraction."""

    archive_path = asset.archive_path
    descriptor = _open_archive_descriptor(archive_path)
    if descriptor is not None:
        if _archive_descriptor_matches(asset, descriptor):
            with os.fdopen(descriptor, "rb") as archive_file:
                archive_file.seek(0)
                yield "cached", archive_file
            return
        try:
            _unlink_archive_descriptor_path(archive_path, descriptor)
        finally:
            os.close(descriptor)
        print(f"缓存压缩包校验失败，已删除并重新下载: {archive_path}")

    print(f"开始下载 {asset.name}")
    _download(
        asset.url,
        archive_path,
        max_bytes=asset.archive_size,
        expected_bytes=asset.archive_size,
    )
    descriptor = _open_archive_descriptor(archive_path)
    if descriptor is None:
        raise OSError(f"下载后找不到压缩包: {archive_path}")
    if not _archive_descriptor_matches(asset, descriptor):
        try:
            _unlink_archive_descriptor_path(archive_path, descriptor)
        finally:
            os.close(descriptor)
        raise ValueError(f"下载的压缩包校验失败，已删除: {asset.name}")
    with os.fdopen(descriptor, "rb") as archive_file:
        archive_file.seek(0)
        yield "downloaded", archive_file


def _llama_required_names(backend: str) -> List[str]:
    required_names = list(LLAMA_REQUIRED_CPU_LIBRARIES)
    if backend == "vulkan":
        required_names.extend(LLAMA_REQUIRED_VULKAN_LIBRARIES)
    elif backend == "cuda":
        required_names.append("libggml-cuda.so")
    return required_names


def _llama_library_manifest(
    root: Path,
) -> dict[str, dict[str, int | str]] | None:
    try:
        root_descriptor = _open_directory_nofollow(root)
    except (OSError, ValueError):
        return None
    try:
        return _llama_library_manifest_at(root_descriptor)
    finally:
        os.close(root_descriptor)


def _llama_library_manifest_at(
    root_descriptor: int,
) -> dict[str, dict[str, int | str]] | None:
    try:
        entry_names = sorted(os.listdir(root_descriptor))
    except OSError:
        return None

    manifest: dict[str, dict[str, int | str]] = {}
    for entry_name in entry_names:
        if ".so" not in entry_name:
            continue
        library_manifest = _regular_file_manifest_at(
            root_descriptor,
            Path(entry_name),
        )
        if library_manifest is None:
            return None
        manifest[entry_name] = library_manifest
    return manifest or None


def _llama_marker_payload(
    asset: Asset,
    backend: str,
    manifest: dict[str, dict[str, int | str]],
) -> dict[str, object]:
    return {
        "schema": LLAMA_READY_MARKER_SCHEMA,
        "backend": backend,
        "archive": asset.name,
        "archive_sha256": asset.sha256,
        "libraries": manifest,
    }


def _write_llama_ready_marker(
    asset: Asset,
    backend: str,
    root: Path,
    manifest: dict[str, dict[str, int | str]],
) -> None:
    payload = json.dumps(
        _llama_marker_payload(asset, backend, manifest),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    (root / LLAMA_READY_MARKER).write_text(f"{payload}\n", encoding="utf-8")


def _llama_target_ready(target_dir: Path, asset: Asset, backend: str) -> bool:
    expected_manifest = LLAMA_CPP_OFFICIAL_MANIFESTS.get(backend)
    if expected_manifest is None:
        return False
    try:
        root_descriptor = _open_directory_nofollow(target_dir)
    except (OSError, ValueError):
        return False
    try:
        manifest = _llama_library_manifest_at(root_descriptor)
        if manifest != expected_manifest:
            return False
        if any(name not in manifest for name in _llama_required_names(backend)):
            return False
        payload = _read_bounded_json_marker_at(
            root_descriptor,
            LLAMA_READY_MARKER,
            MAX_LLAMA_READY_MARKER_BYTES,
        )
    finally:
        os.close(root_descriptor)

    if payload is _MISSING_MARKER:
        # Unlike model artifacts, runtime libraries are small enough to rebuild;
        # never trust a legacy directory that lacks an authenticated-source marker.
        return False
    return payload == _llama_marker_payload(asset, backend, expected_manifest)


def _llama_backup_path(target_dir: Path) -> Path:
    return target_dir.with_name(f".{target_dir.name}.capswriter-llama-backup")


def _recover_llama_backup(target_dir: Path) -> None:
    backup_path = _llama_backup_path(target_dir)
    if not _path_lexists(backup_path):
        return
    if _path_lexists(target_dir):
        _remove_path(backup_path)
    else:
        os.replace(backup_path, target_dir)


def _llama_binaries_ready() -> bool:
    backend = os.getenv("CAPSWRITER_LLAMA_BACKEND", "cpu").strip().lower()
    asset = LLAMA_CPP_ASSETS.get(backend)
    if asset is None:
        return False

    for target_dir in LLAMA_TARGET_DIRS:
        if not _llama_target_ready(target_dir, asset, backend):
            return False
    return bool(LLAMA_TARGET_DIRS)


def _archive_member_parts(root: Path, member_name: str) -> tuple[str, ...]:
    """Return a validated, normalized archive path without filesystem links."""

    _safe_archive_path(root, member_name)
    return PurePosixPath(member_name).parts


def _archive_link_target_parts(
    member: tarfile.TarInfo,
    member_parts: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve a tar link lexically and reject targets outside the archive."""

    link_name = member.linkname
    if not link_name.strip() or "\\" in link_name:
        raise ValueError(f"压缩包链接目标不安全: {member.name!r} -> {link_name!r}")

    link_path = PurePosixPath(link_name)
    if link_path.is_absolute():
        raise ValueError(f"压缩包链接目标不安全: {member.name!r} -> {link_name!r}")

    # POSIX symlink targets are relative to the link's parent. Tar hard-link
    # targets are archive-root relative.
    parts = list(member_parts[:-1] if member.issym() else ())
    for part in link_path.parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise ValueError(
                    f"压缩包链接目标越界: {member.name!r} -> {link_name!r}"
                )
            parts.pop()
            continue
        parts.append(part)

    if not parts:
        raise ValueError(f"压缩包链接目标不安全: {member.name!r} -> {link_name!r}")
    return tuple(parts)


def _copy_regular_file(source: Path, destination: Path) -> None:
    """Atomically replace destination without following a pre-existing link."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            with source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, length=DOWNLOAD_BLOCK_SIZE)
            os.fchmod(output.fileno(), 0o755)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _populate_llama_target(
    target_dir: Path,
    shared_libraries: List[Path],
) -> None:
    for library_path in shared_libraries:
        _copy_regular_file(library_path, target_dir / library_path.name)

    cpu_backend = target_dir / "libggml-cpu.so"
    if cpu_backend.exists():
        return
    for candidate_name in [
        "libggml-cpu-x64.so",
        "libggml-cpu-haswell.so",
        "libggml-cpu-sse42.so",
    ]:
        candidate_path = target_dir / candidate_name
        if candidate_path.exists():
            _copy_regular_file(candidate_path, cpu_backend)
            return


def _promote_llama_staging_dirs(staging_dirs: dict[Path, Path]) -> None:
    backups: dict[Path, Path] = {}
    promoted_targets: List[Path] = []
    try:
        for target_dir in staging_dirs:
            backup_path = _llama_backup_path(target_dir)
            if _path_lexists(backup_path):
                _remove_path(backup_path)
            if _path_lexists(target_dir):
                os.replace(target_dir, backup_path)
                backups[target_dir] = backup_path

        for target_dir, staging_dir in staging_dirs.items():
            os.replace(staging_dir, target_dir)
            promoted_targets.append(target_dir)
    except Exception:
        for target_dir in reversed(promoted_targets):
            if _path_lexists(target_dir):
                _remove_path(target_dir)
        for target_dir, backup_path in backups.items():
            if _path_lexists(backup_path) and not _path_lexists(target_dir):
                os.replace(backup_path, target_dir)
        raise

    for backup_path in backups.values():
        if _path_lexists(backup_path):
            _remove_path(backup_path)


def _extract_llama_binaries(
    archive: Path | BinaryIO,
    *,
    asset: Asset | None = None,
    backend: str | None = None,
) -> None:
    selected_backend = (
        os.getenv("CAPSWRITER_LLAMA_BACKEND", "cpu").strip().lower()
        if backend is None
        else backend
    )
    selected_asset = LLAMA_CPP_ASSETS.get(selected_backend) if asset is None else asset
    if selected_asset is None:
        raise ValueError(f"不支持的 llama.cpp backend: {selected_backend}")

    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        if isinstance(archive, (str, os.PathLike)):
            tar_context = tarfile.open(archive, "r:gz")
        else:
            archive.seek(0)
            tar_context = tarfile.open(fileobj=archive, mode="r:gz")
        with tar_context as tar_file:
            members = tar_file.getmembers()
            if len(members) > MAX_LLAMA_ARCHIVE_MEMBERS:
                raise ValueError(
                    "llama.cpp 压缩包成员过多: "
                    f"{len(members)} > {MAX_LLAMA_ARCHIVE_MEMBERS}"
                )

            members_by_path: dict[tuple[str, ...], tarfile.TarInfo] = {}
            regular_file_bytes = 0
            for member in members:
                member_parts = _archive_member_parts(temp_dir, member.name)
                if not member_parts:
                    if member.isdir():
                        continue
                    raise ValueError(f"压缩包成员路径不安全: {member.name!r}")
                if member_parts in members_by_path:
                    raise ValueError(f"压缩包成员路径重复: {member.name!r}")
                if not (
                    member.isfile()
                    or member.isdir()
                    or member.issym()
                    or member.islnk()
                ):
                    raise ValueError(f"压缩包成员类型不安全: {member.name!r}")
                if member.isfile():
                    if member.size < 0 or member.size > MAX_LLAMA_ARCHIVE_MEMBER_BYTES:
                        raise ValueError(
                            f"压缩包成员过大: {member.name!r} ({member.size} bytes)"
                        )
                    regular_file_bytes += member.size
                    if regular_file_bytes > MAX_LLAMA_ARCHIVE_EXTRACTED_BYTES:
                        raise ValueError(
                            "llama.cpp 压缩包解压大小超过上限: "
                            f"{regular_file_bytes} > {MAX_LLAMA_ARCHIVE_EXTRACTED_BYTES}"
                        )
                members_by_path[member_parts] = member

            resolved_links: dict[tuple[str, ...], tuple[str, ...]] = {}

            def resolve_regular_target(
                member_parts: tuple[str, ...],
                chain: frozenset[tuple[str, ...]] = frozenset(),
            ) -> tuple[str, ...]:
                if member_parts in resolved_links:
                    return resolved_links[member_parts]
                if member_parts in chain:
                    raise ValueError(f"压缩包链接形成循环: {'/'.join(member_parts)!r}")

                target_member = members_by_path.get(member_parts)
                if target_member is None:
                    raise ValueError(
                        f"压缩包链接目标不存在: {'/'.join(member_parts)!r}"
                    )
                if target_member.isfile():
                    return member_parts
                if not (target_member.issym() or target_member.islnk()):
                    raise ValueError(
                        f"压缩包链接目标不是普通文件: {'/'.join(member_parts)!r}"
                    )

                target_parts = _archive_link_target_parts(target_member, member_parts)
                resolved = resolve_regular_target(target_parts, chain | {member_parts})
                resolved_links[member_parts] = resolved
                return resolved

            materialized_bytes = regular_file_bytes
            for member_parts, member in members_by_path.items():
                if not (member.issym() or member.islnk()):
                    continue
                target_parts = _archive_link_target_parts(member, member_parts)
                resolved_parts = resolve_regular_target(target_parts, {member_parts})
                resolved_links[member_parts] = resolved_parts
                materialized_bytes += members_by_path[resolved_parts].size
                if materialized_bytes > MAX_LLAMA_ARCHIVE_EXTRACTED_BYTES:
                    raise ValueError(
                        "llama.cpp 压缩包解压大小超过上限: "
                        f"{materialized_bytes} > {MAX_LLAMA_ARCHIVE_EXTRACTED_BYTES}"
                    )

            # Extract regular files ourselves into a fresh 0700 directory.
            # Links are never created on disk; validated aliases are copied as
            # regular files after their complete chain resolves to an archive
            # regular file. This prevents tar extraction from following a host
            # filesystem symlink while retaining release archive SONAME aliases.
            for member_parts, member in members_by_path.items():
                destination = temp_dir.joinpath(*member_parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                extracted = tar_file.extractfile(member)
                if extracted is None:
                    raise ValueError(f"无法读取压缩包成员: {member.name!r}")
                with extracted, destination.open("xb") as output:
                    shutil.copyfileobj(extracted, output, length=DOWNLOAD_BLOCK_SIZE)
                if destination.stat().st_size != member.size:
                    raise ValueError(f"压缩包成员大小不符: {member.name!r}")

            for member_parts, resolved_parts in resolved_links.items():
                source = temp_dir.joinpath(*resolved_parts)
                destination = temp_dir.joinpath(*member_parts)
                if not source.is_file() or source.is_symlink():
                    raise ValueError(
                        f"压缩包链接目标不是普通文件: {'/'.join(resolved_parts)!r}"
                    )
                _copy_regular_file(source, destination)

        shared_libraries = [
            file_path
            for file_path in temp_dir.rglob("*")
            if file_path.is_file() and ".so" in file_path.name
        ]

        if not shared_libraries:
            raise FileNotFoundError("未在 llama.cpp 压缩包中找到 Linux 共享库")

        staging_dirs: dict[Path, Path] = {}
        try:
            for target_dir in LLAMA_TARGET_DIRS:
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                _recover_llama_backup(target_dir)
                staging_dir = Path(
                    tempfile.mkdtemp(
                        prefix=f".{target_dir.name}.capswriter-llama-staging-",
                        dir=target_dir.parent,
                    )
                )
                staging_dirs[target_dir] = staging_dir
                _populate_llama_target(staging_dir, shared_libraries)
                manifest = _llama_library_manifest(staging_dir)
                if manifest is None:
                    raise FileNotFoundError(
                        f"llama.cpp 共享库 staging 目录为空: {target_dir}"
                    )
                _write_llama_ready_marker(
                    selected_asset,
                    selected_backend,
                    staging_dir,
                    manifest,
                )
                if not _llama_target_ready(
                    staging_dir,
                    selected_asset,
                    selected_backend,
                ):
                    raise ValueError(f"llama.cpp staging 标记验证失败: {target_dir}")

            _promote_llama_staging_dirs(staging_dirs)
        finally:
            for staging_dir in staging_dirs.values():
                if _path_lexists(staging_dir):
                    _remove_path(staging_dir)


def _prepare_llama_binaries() -> int:
    backend = os.getenv("CAPSWRITER_LLAMA_BACKEND", "cpu").strip().lower()
    if backend not in LLAMA_CPP_ASSETS:
        print(f"不支持的 llama.cpp backend: {backend}", file=sys.stderr)
        return 1

    for target_dir in LLAMA_TARGET_DIRS:
        _recover_llama_backup(target_dir)
    if _llama_binaries_ready():
        print(f"llama.cpp Linux 共享库已就绪，backend={backend}，跳过下载")
        return 0

    asset = LLAMA_CPP_ASSETS[backend]
    try:
        with _ensure_verified_archive(asset) as (archive_source, archive_file):
            if archive_source == "cached":
                print(
                    "发现已验证 llama.cpp 压缩包，直接解压: "
                    f"{asset.archive_path}"
                )
            try:
                _extract_llama_binaries(
                    archive_file,
                    asset=asset,
                    backend=backend,
                )
            except Exception as error:
                print(f"解压 llama.cpp Linux 共享库失败: {error}", file=sys.stderr)
                return 1
    except Exception as error:
        print(f"下载 llama.cpp 压缩包失败: {asset.name}: {error}", file=sys.stderr)
        return 1

    if not _llama_binaries_ready():
        print("llama.cpp Linux 共享库解压后仍不完整", file=sys.stderr)
        return 1

    print(f"llama.cpp Linux 共享库已准备完成，backend={backend}")
    return 0


def _resolve_model_type() -> str:
    """env > ServerConfig class default.

    download_models.py 在 entrypoint.sh 內早於 start_server_docker.py 跑,
    那時 fork_server.env_config 還沒 setattr 過 ServerConfig, 所以需要
    在這獨立讀一次 env。"""
    return (
        os.environ.get("CAPSWRITER_MODEL_TYPE", ServerConfig.model_type)
        .strip()
        .lower()
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _hugging_face_digest(url: str) -> tuple[str, int]:
    # Read the publisher checksum from Hub metadata before following the CDN
    # redirect. The downloaded bytes must match this checksum before promotion.
    request = urllib.request.Request(url, method="HEAD")
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        response = opener.open(request, timeout=_download_timeout_seconds())
    except urllib.error.HTTPError as exc:
        if exc.code not in {301, 302, 303, 307, 308}:
            raise
        response = exc
    with response:
        digest = response.headers.get("X-Linked-Etag", "").strip('"').lower()
        size = response.headers.get("X-Linked-Size", "")
    if not re.fullmatch("[0-9a-f]{64}", digest) or not size.isdecimal():
        raise ValueError("Hugging Face did not publish a file checksum; set CAPSWRITER_QWEN_GGUF_SHA256")
    return digest, int(size)


def _override_ready(
    source: FullGGUFCheckpoint,
    cache_dir: Path | None = None,
    *,
    local_path: Path | None = None,
) -> bool:
    if source.url == "local":
        path = source.model_path if local_path is None else local_path
        try:
            root = _open_directory_nofollow(path.parent)
            try:
                fd = _open_regular_file_at(root, Path(path.name))
                try:
                    _check_gguf_header(fd)
                    if source.sha256:
                        manifest = _regular_file_manifest_from_descriptor(fd)
                        if not manifest or manifest["sha256"] != source.sha256:
                            raise ValueError("Local Qwen GGUF SHA-256 does not match")
                finally:
                    os.close(fd)
            finally:
                os.close(root)
        except OSError as exc:
            raise ValueError(f"Place the full-audio Qwen GGUF at {source.model_path} or model-imports/custom.gguf") from exc
        return True

    try:
        root = _open_directory_nofollow(source.cache_dir if cache_dir is None else cache_dir)
    except (OSError, ValueError):
        return False
    try:
        marker = _read_bounded_json_marker_at(root, QWEN_OVERRIDE_MARKER, 4096)
        if not isinstance(marker, dict) or marker.get("url") != source.url:
            return False
        digest, size = marker.get("sha256"), marker.get("size")
        if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or type(size) is not int or not 24 <= size <= MAX_MODEL_BYTES
                or (source.sha256 is not None and digest != source.sha256)
                or (source.size is not None and size != source.size)):
            return False
        return _regular_file_manifest_at(root, Path(MODEL_FILENAME)) == {"sha256": digest, "size": size}
    finally:
        os.close(root)


def _check_gguf_header(descriptor: int) -> None:
    header = os.pread(descriptor, 8, 0)
    if (header[:4] != b"GGUF" or int.from_bytes(header[4:8], "little") not in {2, 3}
            or not 24 <= os.fstat(descriptor).st_size <= MAX_MODEL_BYTES):
        raise ValueError("Expected a little-endian GGUF v2 or v3 model within the size limit")


def _verified_gguf_manifest(
    directory: int, filename: str, sha256: str, size: int | None,
) -> dict[str, int | str] | None:
    try:
        fd = _open_regular_file_at(directory, Path(filename))
    except (OSError, ValueError):
        return None
    try:
        try:
            _check_gguf_header(fd)
        except ValueError:
            return None
        if size is not None and os.fstat(fd).st_size != size:
            return None
        manifest = _regular_file_manifest_from_descriptor(fd)
        return manifest if manifest and manifest["sha256"] == sha256 else None
    finally:
        os.close(fd)


def _publish_override(source: FullGGUFCheckpoint, staging: Path, digest: str, size: int | None) -> bool:
    directory = _open_directory_nofollow(staging)
    try:
        manifest = _verified_gguf_manifest(directory, MODEL_FILENAME, digest, size)
    finally:
        os.close(directory)
    if manifest is None:
        return False
    marker = {"url": source.url, **manifest}
    (staging / QWEN_OVERRIDE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    _publish_checkpoint_files(staging, source.cache_dir, [Path(MODEL_FILENAME), Path(QWEN_OVERRIDE_MARKER)])
    return True


def _prepare_override_model(source: FullGGUFCheckpoint) -> None:
    if source.sha256 is None:
        digest, expected_size = _hugging_face_digest(source.url)
    else:
        digest, expected_size = source.sha256, source.size
    if expected_size is not None and not 24 <= expected_size <= MAX_MODEL_BYTES:
        raise ValueError("Full GGUF file size is outside the supported range")

    cache_parent = source.cache_dir.parent
    require_model_volume_path(source.cache_dir)
    os.close(_open_directory_nofollow(cache_parent, create=True))
    with tempfile.TemporaryDirectory(prefix=".model-", dir=cache_parent) as temp:
        staging = Path(temp)
        model = staging / MODEL_FILENAME
        _download(source.url, model, max_bytes=MAX_MODEL_BYTES, expected_bytes=expected_size)
        if not _publish_override(source, staging, digest, expected_size):
            raise ValueError("Full GGUF file SHA-256 mismatch or invalid GGUF")


def _reuse_cached_override(source: FullGGUFCheckpoint) -> bool:
    """The same GGUF may have been installed from a mirror or an older preset."""
    parent = source.cache_dir.parent
    try:
        parent_fd = _open_directory_nofollow(parent)
    except FileNotFoundError:
        return False
    try:
        names = os.listdir(parent_fd)
    finally:
        os.close(parent_fd)
    for name in names:
        if not re.fullmatch(r"[0-9a-f]{64}|\.[0-9a-f]{64}\.capswriter-backup", name):
            continue
        try:
            directory = _open_directory_nofollow(parent / name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        try:
            marker = _read_bounded_json_marker_at(directory, QWEN_OVERRIDE_MARKER, 4096)
            if source.sha256:
                digest = source.sha256
                if isinstance(marker, dict) and marker.get("sha256") not in (None, digest):
                    continue
            else:
                if not isinstance(marker, dict) or marker.get("url") != source.url:
                    continue
                digest = marker.get("sha256")
                if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                    continue
            with tempfile.TemporaryDirectory(prefix=".model-", dir=parent) as temp:
                staging = Path(temp)
                try:
                    info = os.stat(MODEL_FILENAME, dir_fd=directory, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    os.link(MODEL_FILENAME, staging / MODEL_FILENAME, src_dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if _publish_override(source, staging, digest, source.size):
                    return True
        finally:
            os.close(directory)
    return False


def _reuse_imported_override(source: FullGGUFCheckpoint) -> bool:
    path = local_checkpoint_source()
    if not source.sha256 or not _path_lexists(path):
        return False
    parent = source.cache_dir.parent
    directory = _open_directory_nofollow(path.parent)
    try:
        if not _verified_gguf_manifest(directory, path.name, source.sha256, source.size):
            return False
        require_model_volume_path(source.cache_dir)
        os.close(_open_directory_nofollow(parent, create=True))
        with tempfile.TemporaryDirectory(prefix=".model-", dir=parent) as temp:
            staging = Path(temp)
            fd = _open_regular_file_at(directory, Path(path.name))
            with os.fdopen(fd, "rb") as src, (staging / MODEL_FILENAME).open("xb") as dst:
                shutil.copyfileobj(src, dst, length=DOWNLOAD_BLOCK_SIZE)
            return _publish_override(source, staging, source.sha256, source.size)
    finally:
        os.close(directory)


def _extract_crisp_runtime(archive: BinaryIO, staging: Path, *, root: str, asset: Asset) -> None:
    required = {
        f"{root}/{file.name}": (file, size)
        for file, size in zip(asset.required_files, asset.required_sizes, strict=True)
    }
    # Consume the large compressed CUDA bundle once, in its native file order.
    with tarfile.open(fileobj=archive, mode="r|gz") as tar:
        for member in tar:
            if member.name not in required:
                continue
            file, size = required[member.name]
            name = file.name
            if not member.isfile() or member.size != size:
                raise ValueError(f"Unexpected CrispASR runtime file: {name}")
            with tar.extractfile(member) as infile, (staging / name).open("xb") as outfile:
                shutil.copyfileobj(infile, outfile, length=DOWNLOAD_BLOCK_SIZE)
    missing = [file.name for file, _ in required.values() if not (staging / file.name).is_file()]
    if missing:
        raise ValueError(f"Missing CrispASR runtime files: {', '.join(missing)}")
    (staging / "crispasr").chmod(0o755)


def _crisp_ready(asset: Asset) -> bool:
    return asset.is_ready() and os.access(asset.target_dir / "crispasr", os.X_OK)


def _weight_volume_clean(assets: List[Asset], source: FullGGUFCheckpoint | None = None) -> bool:
    local_selected = source is not None and source.url == "local"
    return (
        not local_checkpoint_needs_reconciliation(local_selected)
        and next(stale_model_paths(ASSETS, assets, source, keep_selected_archives=False), None) is None
    )


def _prune_stale_weights(
    assets: List[Asset], source: FullGGUFCheckpoint | None, *, keep_selected_archives: bool,
) -> None:
    for path in stale_model_paths(ASSETS, assets, source, keep_selected_archives=keep_selected_archives):
        print(f"Removing superseded ASR asset: {path}")
        remove_model_path(path)


def _prepare_full_gguf(source: FullGGUFCheckpoint, lock_timeout: float, remove_archives: bool) -> int:
    if sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise ValueError("Full GGUF currently requires a Linux x86-64 container")
    archive_root, runtime_asset = _crisp_asset(crisp_runtime_variant(cohere=source.cohere), source.runtime_version)
    if (not remove_archives and _weight_volume_clean([], source)
            and _crisp_ready(runtime_asset) and _override_ready(source)):
        print("Full GGUF and CrispASR runtime are ready")
        return 0
    with _model_bootstrap_lock(lock_timeout):
        _recover_legacy_qwen_directory()
        if source.url == "local":
            local_path = local_checkpoint_source()
            _override_ready(source, local_path=local_path)
            _prune_stale_weights([], source, keep_selected_archives=False)
            reconcile_local_checkpoint(True)
            if local_path != source.model_path:
                _override_ready(source)
        else:
            reconcile_local_checkpoint(False)
            ready = _override_ready(source) or _reuse_cached_override(source)
            _prune_stale_weights([], source, keep_selected_archives=False)
            if not ready:
                for path in override_checkpoint_paths(source.cache_dir):
                    remove_model_path(path)
                if not _reuse_imported_override(source):
                    _prepare_override_model(source)
        _recover_model_backup(runtime_asset)
        if not _crisp_ready(runtime_asset):
            def extract(archive, staging):
                _extract_crisp_runtime(archive, staging, root=archive_root, asset=runtime_asset)
            with _ensure_verified_archive(runtime_asset) as (_, archive):
                _install_model_asset(runtime_asset, archive, extract=extract)
        if remove_archives:
            _remove_model_archive_cache()
    print("Full GGUF and CrispASR runtime are ready")
    return 0


def _runtime_assets_ready(model_type: str, assets: List[Asset]) -> bool:
    if not all(asset.is_ready() for asset in assets):
        return False
    if model_type in {"qwen_asr", "fun_asr_nano"}:
        return _llama_binaries_ready()
    return True


def _remove_model_archives_requested() -> bool:
    return os.getenv("CAPSWRITER_REMOVE_MODEL_ARCHIVES", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _remove_model_archive_cache() -> None:
    # Model ZIPs are removed after installation regardless of this flag.
    # The optional cleanup also releases the downloader's native runtime archives.
    runtimes = list(LLAMA_CPP_ASSETS.values())
    for version, release in _CRISP_RELEASES.items():
        runtimes.extend(_crisp_asset(variant, version)[1] for variant in release)
    for runtime in runtimes:
        archive = runtime.archive_path
        for path in (archive, archive.with_name(archive.name + ".part")):
            if _path_lexists(path):
                remove_model_path(path)


def _prepare_runtime_assets_locked(model_type: str, assets: List[Asset]) -> int:
    """Run every mutating recovery/download/promotion while holding the lock."""

    for asset in assets:
        if asset.is_ready():
            print(f"模型已就绪，跳过下载: {asset.name}")
            continue

        # A corrupt or obsolete checkpoint in the selected path can also
        # consume several GiB. Release it before fetching the replacement.
        for path in official_checkpoint_paths(asset):
            remove_model_path(path)
        try:
            with _ensure_verified_archive(asset) as (archive_source, archive_file):
                if archive_source == "cached":
                    print(f"发现已验证压缩包，直接解压: {asset.archive_path}")

                print(f"开始解压 {asset.name} -> {asset.target_dir}")
                try:
                    _install_model_asset(asset, archive_file)
                except Exception as error:
                    print(
                        f"模型解压或安装失败: {asset.name}: {error}",
                        file=sys.stderr,
                    )
                    return 1
        except Exception as error:
            print(f"模型压缩包下载失败: {asset.name}: {error}", file=sys.stderr)
            return 1

        if not asset.is_ready():
            print(f"解压完成后仍缺少或损坏模型文件: {asset.name}", file=sys.stderr)
            return 1

        print(f"模型已准备完成: {asset.name}")

    _prune_stale_weights(assets, None, keep_selected_archives=False)
    if model_type in {"qwen_asr", "fun_asr_nano"}:
        result = _prepare_llama_binaries()
        if result != 0:
            return result

    if _remove_model_archives_requested():
        _remove_model_archive_cache()

    return 0


def main() -> int:
    try:
        model_type = require_supported_model(_resolve_model_type(), "CAPSWRITER_MODEL_TYPE")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    try:
        lock_timeout = _bootstrap_lock_timeout_seconds()
    except ValueError as error:
        print(f"模型 bootstrap lock 配置无效: {error}", file=sys.stderr)
        return 1

    remove_archives = _remove_model_archives_requested()
    try:
        override = configured_full_gguf(model_type)
        if override is not None:
            if model_type == COHERE_STANDARD:
                # Validate before evicting the previous selection.
                parse_cohere_final_seconds(os.environ)
                print(f"Cohere Transcribe 2: {override.url.rsplit('/', 1)[-1]}")
            if override.cohere:
                cohere_options(os.environ)
            else:
                full_gguf_decode_options()
            return _prepare_full_gguf(override, lock_timeout, remove_archives)
    except (OSError, RuntimeError, TimeoutError, ValueError, tarfile.TarError, KeyError) as error:
        print(f"{model_type} GGUF preparation failed: {error}", file=sys.stderr)
        return 1

    try:
        assets = ASSETS[model_type]
        # An already verified, exclusive selection can start on a read-only volume.
        if not remove_archives and _weight_volume_clean(assets) and _runtime_assets_ready(model_type, assets):
            print(f"模型与 llama.cpp runtime 已就绪，跳过 bootstrap: {model_type}")
            return 0
        with _model_bootstrap_lock(lock_timeout):
            _recover_legacy_qwen_directory()
            reconcile_local_checkpoint(False)
            for asset in assets:
                _recover_legacy_checkpoint(asset)
                _recover_model_backup(asset)
            _prune_stale_weights(assets, None, keep_selected_archives=True)
            if _runtime_assets_ready(model_type, assets):
                _prune_stale_weights(assets, None, keep_selected_archives=False)
                print(f"模型与 llama.cpp runtime 已由其他进程准备完成: {model_type}")
                if remove_archives:
                    _remove_model_archive_cache()
                return 0
            return _prepare_runtime_assets_locked(model_type, assets)
    except (OSError, RuntimeError, TimeoutError, ValueError) as error:
        print(f"模型准备失败: {error}", file=sys.stderr)
        return 1


_register_bundled_cuda()


if __name__ == "__main__":
    sys.exit(main())
