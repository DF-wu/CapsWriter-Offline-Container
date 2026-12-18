"""Resolve saved daily settings before Docker hardware probing and downloads."""
from __future__ import annotations
import os
import sys
from fork_server.settings import SettingsStore
from fork_server.http_api.runtime_config import ConfigError
from fork_server.qwen_override import (
    BACKEND_ENV, COHERE_BACKEND_ENV, SOURCE_ENV, configured_full_gguf, full_gguf_backend,
)


def bootstrap_environment(environ):
    store = SettingsStore(environ)
    merged = store.environment()
    injected = [key for key in merged if merged[key] != environ.get(key)]
    # Pass the validated choices to the shell, which compares exact strings.
    # Normalize explicit values after tracking which keys came from settings.
    for field in store.fields:
        if field.choices:
            merged[field.env] = store.effective[field.key]
    if SOURCE_ENV in merged:
        merged[SOURCE_ENV] = merged[SOURCE_ENV].strip()
    merged.pop("CAPSWRITER_RESOLVED_CRISP_BACKEND", None)
    if not merged.get("CAPSWRITER_INFERENCE_URL", "").strip():
        checkpoint = configured_full_gguf(merged["CAPSWRITER_MODEL_TYPE"], merged)
        if checkpoint is not None:
            backend = full_gguf_backend(merged, cohere=checkpoint.cohere)
            merged[COHERE_BACKEND_ENV if checkpoint.cohere else BACKEND_ENV] = backend
            merged["CAPSWRITER_RESOLVED_CRISP_BACKEND"] = backend
    merged["CAPSWRITER_SETTINGS_INJECTED_KEYS"] = ",".join(injected)
    merged["CAPSWRITER_SETTINGS_BOOTSTRAPPED"] = "1"
    return merged


def main():
    try:
        environment = bootstrap_environment(os.environ)
    except ConfigError as exc:
        print(f"CapsWriter configuration error: {exc}", file=sys.stderr)
        return 2
    os.execvpe("bash", ["bash", *sys.argv[1:]], environment)


if __name__ == "__main__":
    raise SystemExit(main())
