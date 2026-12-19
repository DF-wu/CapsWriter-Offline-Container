#!/bin/sh
set -eu

configure_full_cpu_backend() {
  export CAPSWRITER_LLAMA_BACKEND="cpu"
  export CAPSWRITER_QWEN_VULKAN_ENABLE="false"
  export CAPSWRITER_FUNASR_VULKAN_ENABLE="false"
  export CAPSWRITER_QWEN_USE_CUDA="false"
  export CAPSWRITER_FUNASR_USE_CUDA="false"
}

configure_backend() {
  # Resolve persisted model/hardware before downloads and backend probing.
  if [ "${CAPSWRITER_SETTINGS_BOOTSTRAPPED:-}" != "1" ]; then
    exec python -m fork_server.settings_bootstrap "$0" "$@"
  fi

  inference_hardware="${CAPSWRITER_INFERENCE_HARDWARE:-${CAPSWRITER_GPU_MODE:-auto}}"
  model_type="${CAPSWRITER_MODEL_TYPE:-qwen_asr}"
  qwen_preset="${CAPSWRITER_QWEN_PRESET:-default}"
  if [ -n "${CAPSWRITER_RESOLVED_CRISP_BACKEND:-}" ]; then
    # The full checkpoint uses its own native runtime. Keep split-model
    # flags out of its bootstrap/probe path, including split CPU fallback.
    configure_full_cpu_backend
    label="$model_type"
    if [ "$model_type" = "qwen_asr" ]; then
      label="Qwen full GGUF override"
    fi
    case "$CAPSWRITER_RESOLVED_CRISP_BACKEND" in
      cpu) echo "[capswriter] $label uses the CrispASR CPU backend" ;;
      cuda)
        if [ ! -e /dev/nvidiactl ]; then
          echo "[capswriter] CrispASR CUDA requires an NVIDIA GPU exposed to the container" >&2
          exit 1
        fi
        if [ ! -f /opt/capswriter/crisp-cuda/nvidia/cublas/lib/libcublas.so.12 ]; then
          echo "[capswriter] Missing CrispASR CUDA 12 libraries. Pull the current CapsWriter server image and recreate the container." >&2
          exit 1
        fi
        echo "[capswriter] $label requests the CrispASR CUDA backend"
        ;;
      *) echo "[capswriter] CrispASR backend must be cpu or cuda" >&2; exit 1 ;;
    esac
    return
  fi
  requested_backend="${CAPSWRITER_LLAMA_BACKEND:-auto}"
  p4_optimization="$(python -m fork_server.llama_backend)"
  case "$requested_backend" in
    auto|cpu|vulkan|cuda) ;;
    *) echo "[capswriter] invalid CAPSWRITER_LLAMA_BACKEND: $requested_backend" >&2; exit 1 ;;
  esac
  if [ "$requested_backend" = "cuda" ] && [ "$p4_optimization" != "true" ]; then
    echo "[capswriter] CUDA SM61 requires CAPSWRITER_TESLA_P4_OPTIMIZATION=true" >&2
    exit 1
  fi
  llama_backend="cpu"

  gpu_visible="false"
  nvidia_visible="false"
  if [ -e /dev/nvidiactl ] || [ -d /dev/dri ]; then
    gpu_visible="true"
  fi
  if [ -e /dev/nvidiactl ]; then
    nvidia_visible="true"
  fi

  if [ "$inference_hardware" = "cpu" ] || [ "$requested_backend" = "cpu" ]; then
    llama_backend="cpu"
  elif [ "$model_type" = "qwen_asr" ] && [ "$qwen_preset" = "cpu_only" ]; then
    llama_backend="cpu"
  elif [ "$model_type" = "qwen_asr" ] && [ "$qwen_preset" = "low_vram_gpu" ]; then
    llama_backend="cpu"
  elif [ "$requested_backend" = "vulkan" ]; then
    if [ "$gpu_visible" = "true" ]; then
      llama_backend="vulkan"
    fi
  elif [ "$p4_optimization" = "true" ]; then
    if [ "$nvidia_visible" != "true" ] || [ ! -f /opt/capswriter/llama-cuda/runtime.json ]; then
      echo "[capswriter] Tesla P4 optimization requires NVIDIA GPU access and the bundled SM61 runtime" >&2
      exit 1
    fi
    llama_backend="cuda"
    echo "[capswriter] Tesla P4 optimization enabled"
  elif [ "$gpu_visible" = "true" ]; then
    llama_backend="vulkan"
  else
    llama_backend="cpu"
  fi

  if [ "$llama_backend" = "vulkan" ] || [ "$llama_backend" = "cuda" ]; then
    export CAPSWRITER_LLAMA_BACKEND="$llama_backend"
    # Historical flags mean decoder GPU offload for either native backend.
    export CAPSWRITER_QWEN_VULKAN_ENABLE="true"
    export CAPSWRITER_FUNASR_VULKAN_ENABLE="true"
    if [ "$nvidia_visible" = "true" ]; then
      export CAPSWRITER_QWEN_USE_CUDA="true"
      export CAPSWRITER_FUNASR_USE_CUDA="true"
    else
      export CAPSWRITER_QWEN_USE_CUDA="false"
      export CAPSWRITER_FUNASR_USE_CUDA="false"
    fi
    echo "[capswriter] selected llama backend: $llama_backend"

  else
    configure_full_cpu_backend
    if [ "$inference_hardware" != "cpu" ] && [ "$nvidia_visible" = "true" ] &&
       [ "$model_type" = "qwen_asr" ] && [ "$qwen_preset" = "low_vram_gpu" ]; then
      export CAPSWRITER_QWEN_USE_CUDA="true"
      echo "[capswriter] qwen preset low_vram_gpu enabled: ONNX on GPU, llama on CPU"
      return
    fi
    if [ "$inference_hardware" = "gpu" ] || [ "$inference_hardware" = "auto" ]; then
      echo "[capswriter] GPU runtime unavailable, falling back to CPU backend"
    else
      echo "[capswriter] CPU mode forced"
    fi
  fi
}

gpu_backend_configured() {
  [ "${CAPSWRITER_LLAMA_BACKEND:-cpu}" = "cuda" ] ||
    [ "${CAPSWRITER_LLAMA_BACKEND:-cpu}" = "vulkan" ] ||
    [ "${CAPSWRITER_QWEN_USE_CUDA:-false}" = "true" ] ||
    [ "${CAPSWRITER_FUNASR_USE_CUDA:-false}" = "true" ] ||
    [ "${CAPSWRITER_QWEN_VULKAN_ENABLE:-false}" = "true" ] ||
    [ "${CAPSWRITER_FUNASR_VULKAN_ENABLE:-false}" = "true" ]
}

fallback_to_cpu() {
  configure_full_cpu_backend
  echo "[capswriter] selected GPU backend failed, retrying the full CPU backend"
}

prepare_and_probe_cpu_fallback() {
  if [ "${CAPSWRITER_LLAMA_BACKEND:-cpu}" = "cuda" ]; then
    echo "[capswriter] CUDA backend failed; refusing CPU fallback" >&2
    exit 1
  fi
  fallback_to_cpu
  python /app/docker/server/download_models.py
  if ! python /app/docker/server/probe_backend.py; then
    echo "[capswriter] full CPU backend probe failed; refusing to start" >&2
    exit 1
  fi
}

if [ "$#" -eq 0 ] && [ -n "${CAPSWRITER_INFERENCE_URL:-}" ]; then
  if [ "${CAPSWRITER_SETTINGS_BOOTSTRAPPED:-}" != "1" ]; then
    exec python -m fork_server.settings_bootstrap "$0" "$@"
  fi
  exec python /app/start_server_docker.py
fi

configure_backend "$@"

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

if gpu_backend_configured; then
  if ! python /app/docker/server/download_models.py; then
    echo "[capswriter] selected GPU backend bootstrap failed" >&2
    prepare_and_probe_cpu_fallback
  elif ! python /app/docker/server/probe_backend.py; then
    prepare_and_probe_cpu_fallback
  fi
else
  python /app/docker/server/download_models.py
fi

if [ "${CAPSWRITER_INFERENCE_SERVICE:-}" = "1" ]; then
  exec python -m fork_server.inference_service
fi

exec python /app/start_server_docker.py
