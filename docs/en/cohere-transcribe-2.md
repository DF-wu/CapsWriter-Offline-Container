# Cohere Transcribe 2 in CapsWriter v4

[繁體中文](../zh-TW/cohere-transcribe-2.md) · [Measurements](../V4.md) · [Migration](migration-v3-to-v4.md)

Use the Windows client with a Linux x86-64 Docker Server. Inference stays on your server and requires no Cohere API key. The native Windows and Intel Mac servers retain their existing model choices.

| `CAPSWRITER_MODEL_TYPE` | Q8_0 weights | Sources |
| --- | ---: | --- |
| `cohere-transcribe-2.0` | 2.31 GB | [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) |
| `cohere-transcribe-2.0-nano` | 504 MB | [Cohere Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) |

## Deploy or change models

1. Back up Compose, `.env`, settings, model volumes and custom weights. A switch removes the previous managed weights before downloading the selection. Use separate projects, ports and volumes for side-by-side runs.
2. Use a v4 image containing this feature. From the v4 checkout, run `docker build -f docker/server/Dockerfile -t capswriter-server:v4-local .` and set `CAPSWRITER_SERVER_IMAGE=capswriter-server:v4-local` in `.env`. Keep your API credentials and add these settings.

```dotenv
CAPSWRITER_MODEL_TYPE=cohere-transcribe-2.0
CAPSWRITER_COHERE_BACKEND=cpu
CAPSWRITER_COHERE_TRANSCRIPT_MODE=verbatim
CAPSWRITER_NUM_THREADS=4
```

3. For NVIDIA, enable the Compose NVIDIA block, set `CAPSWRITER_INFERENCE_HARDWARE=gpu` and select `CAPSWRITER_COHERE_BACKEND=cuda`. CUDA initialization failures stop startup. Select `cpu` explicitly to switch back. Qwen source, digest, temperature and backend overrides do not affect Cohere.
4. Run `docker compose up -d capswriter-server`. First start downloads the selected checkpoint and [CrispASR v0.8.60](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.60) and verifies sizes and SHA-256 digests. For offline use, prepare the same image and volume on a connected host with matching CPU features and backend. Stop it and copy the entire volume. For Web-managed selection, explicitly set `CAPSWRITER_MODEL_TYPE=`, recreate the container, select the model in settings, save and restart.
5. For [split deployment](../inference-service.md) run `docker compose -f compose.inference.yml up -d --build` to update both services. The gateway provides only `whisper-1` for segmented HTTP requests.

## Verify

With HTTP enabled, check the model in `/ready` and authenticated `/v1/models`. This example assumes the standard checkpoint in a single service and an exported HTTP API key.

```sh
curl --fail-with-body http://127.0.0.1:6017/v1/audio/transcriptions \
  -H "Authorization: Bearer $CAPSWRITER_HTTP_API_KEY" \
  -F file=@sample.wav -F model=cohere-transcribe-2.0 -F language=en \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

- The active Cohere ID and `whisper-1` use the same segmented path with native word starts when alignment succeeds. Incomplete timing data can fall back to estimates. Requests cannot switch weights. Use `capswriter-crispasr` for native whole-file subtitles or distinct stereo channel labels. Isolated long files load a second copy of the model.
- Use `auto` or `ar de el en es fr it ja ko nl pl pt vi zh`. Auto detection does not report its chosen language. `verbatim` keeps fillers and repetitions. `clean` asks the model to remove them and can produce identical text. Leave HTTP `prompt` empty and omit `temperature` or set it to zero. WebSocket Qwen context is ignored.
- Enable live dictation preview on Windows. WebSocket audio produces segment previews during recording without word alignment. The standard model decodes the whole utterance on release for recordings up to 15 seconds, replacing tentative words at segment boundaries. Allow time for this final pass. Disable preview if the CPU falls behind. Longer dictation still merges segments. HTTP uploads return completed results and reject `stream=true`.

## Roll back

Restore the previous model selection, image and hardware settings, including any Web selection. For Musci, restore `qwen_asr` and its original `CAPSWRITER_QWEN_GGUF_SOURCE` to use CrispASR v0.8.55. Restore the saved model volume or allow a new download, recreate the service and verify a short recording using `whisper-1`.
