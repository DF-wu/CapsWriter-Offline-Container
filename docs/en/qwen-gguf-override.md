# Optional community Qwen3-ASR GGUF

English · [繁體中文](../zh-TW/qwen-gguf-override.md)

CapsWriter V3 prioritizes Qwen3-ASR and maintains Fun-ASR-Nano as the low-latency option. Migrate old SenseVoice and Paraformer settings to `qwen_asr` or `fun_asr_nano`. Operators manage any existing legacy model files.

## Try Musci

For a Linux x86-64 deployment, set these values in the Compose `.env` and recreate the server container.

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

When testing the V3 branch, build the image from its repository root and set `CAPSWRITER_SERVER_IMAGE=capswriter-server:v3-local` in the same `.env` so Compose selects that build.

```sh
docker build -f docker/server/Dockerfile -t capswriter-server:v3-local .
docker compose up -d --force-recreate capswriter-server
docker compose logs capswriter-server
```

Look for `Qwen full GGUF override uses the CrispASR CPU backend` at startup. If the HTTP API is enabled, check `/ready` and send a short recording. Both Qwen backends report the model family `qwen_asr` in `/ready`.

`musci-q4_k` is 1.49 GB and `musci-q8_0` is 2.51 GB. The aliases pin the revision and verify SHA-256. The model and CrispASR v0.8.55 are cached in `.qwen-overrides/` in the models volume and verified on subsequent starts. The 4.70 GB F16 file is available via its file URL. Clear `CAPSWRITER_QWEN_GGUF_SOURCE` and any custom SHA-256, then recreate the container to return to the standard Qwen3-ASR backend. [Musci publisher](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [Community quantizations](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

## Run Musci on NVIDIA

From the checkout containing the CUDA option, build the base server image above and then its CUDA 12 variant.

```sh
docker build -f docker/server/Dockerfile.musci-cuda --build-arg BASE_IMAGE=capswriter-server:v3-local -t capswriter-server:musci-cuda .
```

Enable the NVIDIA device block in `docker-compose.yml` and set these values in `.env`. This example selects Q8_0 and releases its model allocation after five idle minutes.

```dotenv
CAPSWRITER_SERVER_IMAGE=capswriter-server:musci-cuda
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0
CAPSWRITER_QWEN_GGUF_BACKEND=cuda
CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300
```

Recreate the service with `docker compose up -d --force-recreate capswriter-server`. Leave the client's language on automatic for mixed Mandarin and English. Use `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` to keep the model resident between requests. [Server deployment](deployment.md#release-model-memory-while-idle)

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

- Set `CAPSWRITER_QWEN_GGUF_SOURCE` to the public HTTPS URL for a `.gguf` file. Hugging Face `blob` and `resolve` file links work. Use a commit SHA in place of `main` to pin the revision. First boot verifies the Hub's published LFS SHA-256 and size or the configured `CAPSWRITER_QWEN_GGUF_SHA256`. For other HTTPS hosts, provide the SHA-256. Change the revision URL or digest to select a new cached model.
- To use a local GGUF, mount or copy the file as `Qwen3-ASR/custom.gguf` inside the model volume and set `CAPSWRITER_QWEN_GGUF_SOURCE=local`. The first run still needs the CrispASR runtime.
- Supply a complete `qwen3asr` GGUF for CrispASR v0.8.55 with the audio encoder, projector, and decoder. For compatible safetensors checkpoints, run the tagged CrispASR converter outside the serving container and provide the resulting GGUF locally. Merge any LoRA weights into the corresponding base before conversion. Checkpoints that alter the tokenizer, audio preprocessing, or prompt format need individual testing. [CrispASR converter](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## Inference and validation

The full-GGUF runtime uses native Qwen language detection and defaults to temperature zero. With the default CPU backend, the container selects the accelerated binary on CPUs with AVX2, FMA and F16C and the compatible build on other x86-64 CPUs. Tune decoding with `CAPSWRITER_QWEN_GGUF_TEMPERATURE` and `CAPSWRITER_QWEN_GGUF_MAX_TOKENS`. The existing `CAPSWRITER_QWEN_PRESET` and ONNX settings configure the standard split Qwen backend.

Start with a short sentence. Then use the [ASR benchmark](asr-benchmark.md) on matched Taiwanese Mandarin, mixed Mandarin and English, and proper names to measure accuracy and latency. Measure release-to-text latency from the desktop for everyday dictation.

### Repeat the container acceptance test

Use the local V3 image from above, a short WAV with known speech, and a phrase you expect in the transcript. From the repository root, substitute your file and phrase.

```sh
sh docker/server/tests/smoke_musci.sh capswriter-server:v3-local /path/to/hours.wav '下午五点'
```

The first container downloads into a fresh Docker volume and needs access to Hugging Face and GitHub. The script waits for the WebSocket handshake and HTTP readiness, then checks that `json`, `text` and `verbose_json` transcriptions each contain the phrase. A second container mounts the same volume with `--network none` and repeats all checks over loopback. The script returns zero when both runs pass and removes the containers and volume it created. [Same-host benchmark](asr-benchmark.md#axolotl-results)

On 2026-12-01 both runs passed on the Linux host `axolotl` using the project's server Dockerfile. To reproduce the input, download the pinned Mandarin MP3 below and run `ffmpeg -i zh.mp3 -ac 1 -ar 16000 hours.wav`. All six responses contained `九点`. The first run verified the 1,490,915,200-byte Musci Q4_K file. A separate offline run also passed with the model volume mounted read-only. [Audio fixture](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/zh.mp3)
