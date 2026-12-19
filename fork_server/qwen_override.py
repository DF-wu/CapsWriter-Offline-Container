"""Configuration and cache paths for full-audio CrispASR checkpoints."""

from __future__ import annotations

import hashlib
import math
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from fork_server.http_api.runtime_config import ConfigError
from fork_server import native_macos
from fork_server.model_policy import COHERE_STANDARD, COHERE_NANO

SOURCE_ENV = "CAPSWRITER_QWEN_GGUF_SOURCE"
BACKEND_ENV = "CAPSWRITER_QWEN_GGUF_BACKEND"
SHA256_ENV = "CAPSWRITER_QWEN_GGUF_SHA256"
TEMPERATURE_ENV = "CAPSWRITER_QWEN_GGUF_TEMPERATURE"
MAX_TOKENS_ENV = "CAPSWRITER_QWEN_GGUF_MAX_TOKENS"
CRISP_VERSION = "0.8.55"
COHERE_CRISP_VERSION = "0.8.60"
COHERE_BACKEND_ENV = "CAPSWRITER_COHERE_BACKEND"
COHERE_QUANTIZATION_ENV = "CAPSWRITER_COHERE_QUANTIZATION"
CACHE_ROOT = Path("models") / ".qwen-overrides"
MODEL_FILENAME = "model.gguf"
LOCAL_MODEL_PATH = Path("models") / "Qwen3-ASR" / "custom.gguf"
MAX_MODEL_BYTES = 8 * 1024**3


def full_gguf_backend(environ: Mapping[str, str] | None = None, *, cohere=False) -> str:
    env = os.environ if environ is None else environ
    key = COHERE_BACKEND_ENV if cohere else BACKEND_ENV
    backend = env.get(key, "").strip().lower() or "cpu"
    if backend == "vulkan" and not cohere and native_macos.active():
        return backend
    if backend not in {"cpu", "cuda"}:
        raise ConfigError(f"{key} must be cpu or cuda")
    hardware = env.get("CAPSWRITER_INFERENCE_HARDWARE", "").strip() or env.get("CAPSWRITER_GPU_MODE", "")
    if backend == "cuda" and hardware.strip().lower() == "cpu":
        raise ConfigError("CrispASR CUDA conflicts with CPU-only inference hardware")
    return backend


def crisp_runtime_variant(*, cohere=False) -> str:
    """Use the selected CUDA release or a CPU release all visible cores support."""
    if full_gguf_backend(cohere=cohere) == "cuda":
        return "cuda"
    if sys.platform == "linux":
        try:
            lines = Path("/proc/cpuinfo").read_text(encoding="ascii").splitlines()
        except (OSError, UnicodeError):
            return "cpu-legacy"
        features = [set(line.partition(":")[2].split()) for line in lines
                    if line.partition(":")[0].strip() == "flags"]
        required = {"avx2", "fma", "f16c"}
        if cohere:
            required.add("bmi2")
        if features and all(required <= cpu for cpu in features):
            return "cpu"
    return "cpu-legacy"


def crisp_runtime_path(variant: str | None = None, *, version=CRISP_VERSION) -> Path:
    cohere = version == COHERE_CRISP_VERSION
    if variant is None and not cohere and native_macos.active():
        return native_macos.STATE / "build" / full_gguf_backend() / "bin" / "crispasr"
    variant = variant or crisp_runtime_variant(cohere=cohere)
    return CACHE_ROOT / f"crispasr-{version}-{variant}" / "crispasr"

_MUSCI_REPO = "https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF/resolve"
_MUSCI_MODELS = {
    "musci-q4_k": (
        f"{_MUSCI_REPO}/f508fc4f7fcc0b582631f0fb7fb616a47d86f927/musci-asr-qwen-1019-q4_k-imatrix.gguf",
        "9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb",
        1_607_208_832,
    ),
    "musci-q8_0": (
        f"{_MUSCI_REPO}/b6b266e1b268b6ed1234eacd585f8ea4dc50508f/musci-asr-qwen-1019-q8_0.gguf",
        "9ae6398b9c84765ca7f0df34ade7aae3dfc8fb05ae6dcdd24e4e83b3fc075971",
        2506723200,
    ),
}


@dataclass(frozen=True)
class FullGGUFCheckpoint:
    url: str
    sha256: str | None = None
    size: int | None = None
    cohere: bool = False

    @property
    def runtime_version(self) -> str:
        return COHERE_CRISP_VERSION if self.cohere else CRISP_VERSION

    @property
    def runtime_path(self) -> Path:
        return crisp_runtime_path(version=self.runtime_version)

    @property
    def cache_dir(self) -> Path:
        identity = hashlib.sha256(f"{self.url}\n{self.sha256 or ''}".encode()).hexdigest()
        return CACHE_ROOT / identity

    @property
    def model_path(self) -> Path:
        if native_macos.active() and any(self.url == entry[0] for entry in _MUSCI_MODELS.values()):
            return native_macos.STATE / "models" / Path(urlsplit(self.url).path).name
        if self.url == "local":
            return LOCAL_MODEL_PATH
        return self.cache_dir / MODEL_FILENAME


_COHERE_STANDARD_BASE = (
    "https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/resolve/"
    "22225efed010d41d55c7b6e188111088fab07be4/cohere-transcribe-2-"
)
_COHERE_STANDARD_CHECKPOINTS = {
    "q8_0": FullGGUFCheckpoint(
        _COHERE_STANDARD_BASE + "q8_0.gguf",
        "4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820",
        2_313_732_064, cohere=True,
    ),
    "q6_k": FullGGUFCheckpoint(
        _COHERE_STANDARD_BASE + "q6_k.gguf",
        "ec82474c15aaa0b071b58fdb94fb989224fd4d44b1916dbcd0038b8d11a35fc9",
        1_799_415_776, cohere=True,
    ),
    "q4_k": FullGGUFCheckpoint(
        _COHERE_STANDARD_BASE + "q4_k.gguf",
        "1d20179c4e6a1025b88be8b688e0fd3889064d81e78ba035c5dc9d1e1a722960",
        1_251_917_792, cohere=True,
    ),
}
_COHERE_NANO_CHECKPOINT = FullGGUFCheckpoint(
    "https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/resolve/"
    "e6ea048e799a67d0d41085ccb48d72f34a6aaecb/cohere-transcribe-2-nano-q8_0.gguf",
    "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037",
    504_498_240, cohere=True,
)


def configured_full_gguf(model_type: str, environ: Mapping[str, str] | None = None) -> FullGGUFCheckpoint | None:
    if model_type == "qwen_asr":
        return configured_qwen_override(environ)
    if model_type == COHERE_STANDARD:
        env = os.environ if environ is None else environ
        value = env.get(COHERE_QUANTIZATION_ENV, "").strip().lower() or "q6_k"
        quant = {"q8": "q8_0", "q6k": "q6_k", "q4k": "q4_k"}.get(value, value)
        if quant not in _COHERE_STANDARD_CHECKPOINTS:
            raise ConfigError(f"{COHERE_QUANTIZATION_ENV} must be q8_0, q6_k or q4_k")
        return _COHERE_STANDARD_CHECKPOINTS[quant]
    if model_type == COHERE_NANO:
        return _COHERE_NANO_CHECKPOINT
    return None


def configured_qwen_override(environ: Mapping[str, str] | None = None) -> FullGGUFCheckpoint | None:
    env = os.environ if environ is None else environ
    source = env.get(SOURCE_ENV, "").strip()
    digest = env.get(SHA256_ENV, "").strip().lower()
    if digest and not re.fullmatch("[0-9a-f]{64}", digest):
        raise ConfigError(f"{SHA256_ENV} requires a 64-digit SHA-256")
    if not source:
        if digest:
            raise ConfigError(f"{SHA256_ENV} requires {SOURCE_ENV}")
        return None
    if source in _MUSCI_MODELS:
        url, published_digest, size = _MUSCI_MODELS[source]
        if digest and digest != published_digest:
            raise ConfigError(f"{SHA256_ENV} disagrees with the pinned {source} digest")
        return FullGGUFCheckpoint(url, published_digest, size)
    if source == "local":
        return FullGGUFCheckpoint(source, digest or None)

    try:
        url = urlsplit(source)
        host = url.hostname
    except ValueError as exc:
        raise ConfigError(f"{SOURCE_ENV} requires a public HTTPS GGUF file URL") from exc
    if (url.scheme != "https" or not host or "@" in url.netloc
            or url.fragment or not url.path.lower().endswith(".gguf")
            or any(character.isspace() or ord(character) < 32 for character in source)
            or any(part in {"..", "."} for part in unquote(url.path).split("/"))):
        raise ConfigError(f"{SOURCE_ENV} requires a public HTTPS .gguf file URL")
    if host == "huggingface.co":
        parts = url.path.split("/")
        if (url.netloc != host or len(parts) < 6 or not all(parts[1:])
                or parts[3] not in {"resolve", "blob"} or url.query not in {"", "download=true"}):
            raise ConfigError(f"{SOURCE_ENV} requires a Hugging Face file link with a revision")
        parts[3] = "resolve"
        source = url._replace(path="/".join(parts), query="").geturl()
    else:
        if url.query:
            raise ConfigError(f"{SOURCE_ENV} requires an HTTPS GGUF URL without query parameters")
        if not digest:
            raise ConfigError(f"{SHA256_ENV} is required for GGUF URLs outside Hugging Face")
    for name, (published_url, published_digest, size) in _MUSCI_MODELS.items():
        if source == published_url:
            if digest and digest != published_digest:
                raise ConfigError(f"{SHA256_ENV} disagrees with the pinned {name} digest")
            return FullGGUFCheckpoint(published_url, published_digest, size)
    return FullGGUFCheckpoint(source, digest or None)


def full_gguf_decode_options(environ: Mapping[str, str] | None = None) -> dict[str, float | int | None]:
    env = os.environ if environ is None else environ
    raw_temperature = env.get(TEMPERATURE_ENV, "").strip()
    raw_max_tokens = env.get(MAX_TOKENS_ENV, "").strip()
    try:
        temperature = float(raw_temperature) if raw_temperature else 0.0
    except ValueError as exc:
        raise ConfigError(f"{TEMPERATURE_ENV} must be between 0 and 1") from exc
    if not math.isfinite(temperature) or not 0 <= temperature <= 1:
        raise ConfigError(f"{TEMPERATURE_ENV} must be between 0 and 1")
    try:
        max_tokens = int(raw_max_tokens) if raw_max_tokens else None
    except ValueError as exc:
        raise ConfigError(f"{MAX_TOKENS_ENV} must be an integer between 1 and 4096") from exc
    if max_tokens is not None and not 1 <= max_tokens <= 4096:
        raise ConfigError(f"{MAX_TOKENS_ENV} must be an integer between 1 and 4096")
    return {"temperature": temperature, "max_tokens": max_tokens}
