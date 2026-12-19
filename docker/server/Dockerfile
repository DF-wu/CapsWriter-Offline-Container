FROM node:24-alpine@sha256:a0b9bf06e4e6193cf7a0f58816cc935ff8c2a908f81e6f1a95432d679c54fbfd AS web-builder
WORKDIR /web
COPY client/web/package.json client/web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY client/web/ ./
RUN npm run build

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04@sha256:94fd755736cb58979173d491504f0b573247b1745250249415b07fefc738e41f AS llama-cuda-builder
ARG UBUNTU_MIRROR_HOST
RUN if [ -n "$UBUNTU_MIRROR_HOST" ]; then \
        sed -Ei "s#//(archive|security)\.ubuntu\.com/#//${UBUNTU_MIRROR_HOST}/#g" /etc/apt/sources.list; \
    fi \
    && apt-get -o APT::Update::Error-Mode=any update \
    && apt-get install -y --no-install-recommends \
    cmake ninja-build g++ python3 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY docker/server/build_cuda.sh docker/server/package_cuda.py /scripts/
RUN sh /scripts/build_cuda.sh

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04@sha256:85fb7ac694079fff1061a0140fd5b5a641997880e12112d92589c3bbb1e8b7ca
ARG UBUNTU_MIRROR_HOST
COPY --from=llama-cuda-builder /out/ /opt/capswriter/llama-cuda/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    CAPSWRITER_MODEL_TYPE=qwen_asr \
    CAPSWRITER_ENABLE_TRAY=false \
    CAPSWRITER_SERVER_ADDR=0.0.0.0 \
    CAPSWRITER_SERVER_PORT=6016 \
    CAPSWRITER_LOG_DIR=/app/logs \
    CAPSWRITER_INTERACTIVE_ERRORS=false

RUN if [ -n "$UBUNTU_MIRROR_HOST" ]; then \
        sed -Ei "s#//(archive|security)\.ubuntu\.com/#//${UBUNTU_MIRROR_HOST}/#g" /etc/apt/sources.list; \
    fi \
    && apt-get -o APT::Update::Error-Mode=any update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-pip python3-tk tini libgomp1 libvulkan1 libegl1 mesa-vulkan-drivers ca-certificates ffmpeg \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install \
        packaging==26.2 \
        pip==26.1.2 \
        setuptools==83.0.0 \
        wheel==0.47.0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/server-docker.txt requirements/server-docker.lock /app/requirements/

RUN python -m pip install --require-hashes --no-build-isolation -r /app/requirements/server-docker.lock

# Only the full-GGUF CrispASR subprocess adds these CUDA 12 libraries to its
# search path. The split-model decoder and ONNX Runtime use CUDA 11.8.
COPY requirements/crisp-cuda.lock /app/requirements/
RUN python -m pip install --no-deps --only-binary=:all: --require-hashes \
        --target /opt/capswriter/crisp-cuda -r /app/requirements/crisp-cuda.lock

COPY . /app
COPY --from=web-builder /web/dist /app/client/web/dist

RUN mkdir -p /app/logs /app/models /app/model-imports /app/settings \
    && useradd --create-home --shell /bin/bash appuser \
    && chmod +x /app/docker/server/entrypoint.sh \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 6016 6017

HEALTHCHECK --interval=30s --timeout=5s --start-period=20m --retries=5 \
  CMD ["python", "docker/server/healthcheck.py"]

ENTRYPOINT ["/usr/bin/tini", "--", "/app/docker/server/entrypoint.sh"]
