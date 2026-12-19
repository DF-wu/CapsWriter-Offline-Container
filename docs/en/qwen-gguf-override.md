# Optional community Qwen3-ASR GGUF

English · [繁體中文](../zh-TW/qwen-gguf-override.md)

CapsWriter V4 supports Qwen3-ASR, Fun-ASR-Nano and [Cohere Transcribe 2](cohere-transcribe-2.md). Replace old SenseVoice and Paraformer settings with `qwen_asr` or `fun_asr_nano`. The Docker server clears the retired weights installed by its downloader when it prepares the selected model.

## Try Musci

For Intel Ventura, use the [native source guide](macos-intel-server.md) to select CPU or Radeon and verify either pinned Musci checkpoint.

For a Linux x86-64 deployment, set these values in the Compose `.env` and recreate the server container.

```dotenv
CAPSWRITER_SERVER_IMAGE=ghcr.io/df-wu/capswriter-offline-server:latest
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

Use the server image built from the updated source. The rolling image tag in the example picks up the new checkpoint once that image is published. Pull the image and recreate the service to apply the model selection.

```sh
docker compose pull capswriter-server
docker compose up -d --force-recreate capswriter-server
docker compose logs capswriter-server
```

Look for `Qwen full GGUF override uses the CrispASR CPU backend` at startup. If the HTTP API is enabled, check `/ready` and send a short recording. Both Qwen backends report the model family `qwen_asr` in `/ready`.

`musci-q4_k` selects `musci-asr-qwen-1019-q4_k-imatrix.gguf` (1.61 GB) in images built from the updated source. The V3.0.1 quick-start image still selects the original Q4_K file (1.49 GB). Allow network access on first startup after upgrading an existing Q4_K deployment so it can download the new checkpoint. If you set `CAPSWRITER_QWEN_GGUF_SHA256` for the old file, clear it to use the new pinned checksum.

`musci-q8_0` is 2.51 GB. Both aliases pin the revision and SHA-256. The publisher's 4.70 GB F16 checkpoint can also be selected by URL. [Musci publisher](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [Community quantizations](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

The model volume holds one active checkpoint. Keeping the same selection reuses the verified GGUF in `.qwen-overrides/`. Switching from Q4_K to Q8_0 removes Q4_K before the Q8_0 download begins. To return to official Qwen3-ASR, keep `CAPSWRITER_MODEL_TYPE=qwen_asr`, clear both the GGUF source and SHA-256 in `.env`, then recreate the server. [Official Qwen configuration and offline startup](deployment.md#model-persistence-and-bootstrap-locking)

## Run Musci on NVIDIA

The standard Linux amd64 server image includes the CUDA 12 libraries used by CrispASR. The same image runs compatible full Qwen3-ASR GGUF checkpoints on CPU or CUDA. Set the following in the Compose `.env` to use Musci Q8_0 on NVIDIA. The example uses the rolling `:latest` tag. For a reproducible deployment, keep the image pinned by the V4.0.0 quick start.

```dotenv
CAPSWRITER_SERVER_IMAGE=ghcr.io/df-wu/capswriter-offline-server:latest
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0
CAPSWRITER_QWEN_GGUF_BACKEND=cuda
```

On a host configured with NVIDIA Container Toolkit, uncomment the lines between `BEGIN NVIDIA` and `END NVIDIA` under `capswriter-server` in `docker-compose.yml`. This reserves a GPU for the container. Pull the image and recreate the service.

```sh
docker compose pull capswriter-server
docker compose up -d --force-recreate capswriter-server
```

In a Portainer Docker Standalone stack, enable the same NVIDIA block in the stack's Compose file, set the four variables above under **Environment variables**, and redeploy with image pulling enabled. First startup downloads the selected GGUF and CrispASR executable to the model volume.

WebSocket dictation and the optional HTTP transcription API use the checkpoint selected at startup. Leave the client language on automatic for mixed Mandarin and English. To change weights, update the source and recreate the server. For CPU inference with the same weights, set the backend to `cpu` and disable the NVIDIA device reservation on CPU-only hosts.

To release GPU memory after five idle minutes, set `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300`. The default `0` keeps the model resident. [Server deployment](deployment.md#release-model-memory-while-idle)

### Verify idle unloading and wake-up

Enable the HTTP API on a test deployment and prepare a short Mandarin-English WAV. This Bash example uses the key in `CAPSWRITER_HTTP_API_KEY` and the default loopback port. Omitting the `language` field requests automatic detection.

```bash
probe() {
  curl -fsS -H "Authorization: Bearer ${CAPSWRITER_HTTP_API_KEY}" \
    -F model=whisper-1 -F 'file=@mixed.wav' -w '\n%{time_total}s\n' \
    http://127.0.0.1:6017/v1/audio/transcriptions
}
```

1. Set `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0`, recreate the service, and run `probe`. On the host, run `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv` and record the CrispASR PID and memory use. After more than five idle seconds, the same PID should still be present. Run `probe` again for warm latency.
2. Set the interval to `5` and recreate the service. Run `probe` and check the transcript for both languages. Stop sending audio and wait for the CrispASR PID to disappear from the GPU process list. Repeated calls to `curl -fsS http://127.0.0.1:6017/ready` should succeed while the PID remains absent.
3. Run `probe` simultaneously in two terminals. Both requests should return a transcript and share a single new model process. That PID should disappear after the next idle interval. If you have reduced `CAPSWRITER_HTTP_API_TASK_TIMEOUT`, allow for queueing, model loading, and inference together.

On 2026-12-01, Evergarden's 10 GiB RTX 3080 transcribed the same 4.03-second mixed Mandarin-English clip on Musci Q8_0 using automatic language detection. With a three-second idle interval, the CrispASR process released its entire post-transcription GPU allocation of 3,796 MiB (3.71 GiB). The first request after each of three unloads took 1.44, 1.45, and 1.55 seconds end to end. Median warm latency was 0.20 seconds, giving a median wake penalty of about 1.25 seconds. Two simultaneous requests to the sleeping model finished in 1.41 and 1.55 seconds. Starting a fresh container with the model and native runtime cached took 3.80 seconds to reach `/ready`. [Individual measurements and test environment](../reports/evergarden-musci-q8-idle.json) · [ASCEND, CC BY-SA 4.0](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424)

## Supply another checkpoint

**From a URL.** Set `CAPSWRITER_QWEN_GGUF_SOURCE` to the public HTTPS URL for a `.gguf` file. Hugging Face `blob` and `resolve` file links work. Use a commit SHA in place of `main` to pin the revision. First boot verifies the Hub's published LFS SHA-256 and size or the configured `CAPSWRITER_QWEN_GGUF_SHA256`. For other HTTPS hosts, provide the SHA-256. Change the revision URL or digest to select a new checkpoint.

**From a local file.** Set `CAPSWRITER_QWEN_GGUF_SOURCE=local`. With Compose, import your first checkpoint with the commands below. Replace the example path with your GGUF file. Keep the original and set `CAPSWRITER_QWEN_GGUF_SHA256` to its SHA-256 for verification. The import command stops if a checkpoint already exists at the destination.

```sh
docker compose run --rm --no-deps -T --entrypoint sh capswriter-server -ec '
  tmp=$(mktemp /app/model-imports/.incoming.XXXXXX)
  trap "rm -f $tmp" EXIT
  cat > "$tmp"
  ln "$tmp" /app/model-imports/custom.gguf
' < /absolute/path/to/custom.gguf
docker compose up -d --force-recreate capswriter-server
```

The server copies the imported file to `/app/models/Qwen3-ASR/custom.gguf` for inference. The import volume keeps the original for future use. First use of a full GGUF also needs the CrispASR runtime.

When upgrading an existing deployment, switching away from `local` moves the loose `Qwen3-ASR/custom.gguf` file to `/app/model-imports/custom.gguf`. If the files differ, back up each one outside the volumes, resolve the conflict and restart. Detach any single-file bind mount at the active path before switching away. With plain `docker run`, mount a persistent, writable directory or named volume at `/app/model-imports` to preserve local checkpoints across container recreation.

**From safetensors.** Supply a complete `qwen3asr` GGUF for CrispASR v0.8.55 with the audio encoder, projector, and decoder. For compatible safetensors checkpoints, run the tagged CrispASR converter outside the serving container and import the resulting GGUF. Merge any LoRA weights into the corresponding base before conversion. Checkpoints that alter the tokenizer, audio preprocessing, or prompt format need individual testing. [CrispASR converter](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## Inference and validation

The full-GGUF runtime uses native Qwen language detection and defaults to temperature zero. With the default CPU backend, the container selects the accelerated binary on CPUs with AVX2, FMA and F16C and the compatible build on other x86-64 CPUs. Tune decoding with `CAPSWRITER_QWEN_GGUF_TEMPERATURE` and `CAPSWRITER_QWEN_GGUF_MAX_TOKENS`. The existing `CAPSWRITER_QWEN_PRESET` and ONNX settings configure the standard split Qwen backend.

Start with a short sentence. Then use the [ASR benchmark](asr-benchmark.md) on matched Taiwanese Mandarin, mixed Mandarin and English, and proper names to measure accuracy and latency. Measure release-to-text latency from the desktop for everyday dictation.

### Repeat the container acceptance test

Use a short WAV with known speech and a phrase you expect in the transcript. From the `fork-v4.0.0` checkout, pull the matching image and substitute your file and phrase.

```sh
image="ghcr.io/df-wu/capswriter-offline-server:sha-$(git rev-parse HEAD)"
docker pull "$image"
sh docker/server/tests/smoke_musci.sh "$image" /path/to/hours.wav '下午五点'
```

The first container downloads into a fresh Docker volume and needs access to Hugging Face and GitHub. The script waits for the WebSocket handshake and HTTP readiness, then checks that `json`, `text` and `verbose_json` transcriptions each contain the phrase. A second container mounts the same volume with `--network none` and repeats all checks over loopback. The script returns zero when both runs pass and removes the containers and volume it created. [Same-host benchmark](asr-benchmark.md#axolotl-results)

On 2026-12-01 both runs passed on the Linux host `axolotl` using the project's server Dockerfile. To reproduce the input, download the pinned Mandarin MP3 below and run `ffmpeg -i zh.mp3 -ac 1 -ar 16000 hours.wav`. All six responses contained `九点`. The first run verified the 1,490,915,200-byte Musci Q4_K file. A separate offline run also passed with the model volume mounted read-only. [Audio fixture](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/zh.mp3)
