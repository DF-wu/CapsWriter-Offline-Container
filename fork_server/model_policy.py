"""CapsWriter recognition engines and migration diagnostics."""

from fork_server.http_api.runtime_config import ConfigError


COHERE_STANDARD = "cohere-transcribe-2.0"
COHERE_NANO = "cohere-transcribe-2.0-nano"
COHERE_MODELS = (COHERE_STANDARD, COHERE_NANO)
NATIVE_MODEL_TYPES = ("qwen_asr", "fun_asr_nano")
SUPPORTED_MODEL_TYPES = (*NATIVE_MODEL_TYPES, *COHERE_MODELS)
RETIRED_MODEL_TYPES = {"sensevoice": "SenseVoice", "paraformer": "Paraformer"}


def require_supported_model(value: str, setting: str) -> str:
    model_type = value.strip().lower() if isinstance(value, str) else ""
    if model_type in RETIRED_MODEL_TYPES:
        display_name = RETIRED_MODEL_TYPES[model_type]
        raise ConfigError(
            f"{setting}: {display_name} ({model_type}) is retired in CapsWriter V3. "
            f"Set {setting} to qwen_asr (recommended) or fun_asr_nano."
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ConfigError(f"{setting} must be one of: {', '.join(SUPPORTED_MODEL_TYPES)}")
    return model_type
