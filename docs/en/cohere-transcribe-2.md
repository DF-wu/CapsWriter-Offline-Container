# Cohere Transcribe 2 in CapsWriter v4

[繁體中文](../zh-TW/cohere-transcribe-2.md) · [Measurements](../V4.md) · [Migration](migration-v3-to-v4.md)

Use the Windows client with a Linux x86-64 Docker Server. Inference stays on your server and requires no Cohere API key. The native Windows and Intel Mac servers retain their existing model choices.

| `CAPSWRITER_MODEL_TYPE` | Default Q8_0 weights | Sources |
| --- | ---: | --- |
| `cohere-transcribe-2.0` | 2.31 GB | [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) |
| `cohere-transcribe-2.0-nano` | 504 MB | [Cohere Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) |

## Deploy or change models

1. Back up Compose, `.env`, settings, model volumes and custom weights. A switch removes the previous managed weights before downloading the selection. Use separate projects, ports and volumes for side-by-side runs.
2. Use a v4 image containing this feature. From the v4 checkout, run `docker build -f docker/server/Dockerfile -t capswriter-server:v4-local .` and set `CAPSWRITER_SERVER_IMAGE=capswriter-server:v4-local` in `.env`. Keep your API credentials and add these settings.

```dotenv
CAPSWRITER_MODEL_TYPE=cohere-transcribe-2.0
CAPSWRITER_COHERE_QUANTIZATION=q8_0
CAPSWRITER_COHERE_FINAL_SECONDS=15
CAPSWRITER_COHERE_BACKEND=cpu
CAPSWRITER_COHERE_TRANSCRIPT_MODE=verbatim
CAPSWRITER_NUM_THREADS=4
```

3. For NVIDIA, enable the Compose NVIDIA block, set `CAPSWRITER_INFERENCE_HARDWARE=gpu` and select `CAPSWRITER_COHERE_BACKEND=cuda`. CUDA initialization failures stop startup. Select `cpu` explicitly to switch back. Qwen source, digest, temperature and backend overrides do not affect Cohere.
4. Run `docker compose up -d capswriter-server`. First start downloads the selected checkpoint and [CrispASR v0.8.60](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.60) and verifies sizes and SHA-256 digests. For offline use, prepare the same image and volume on a connected host with matching CPU features and backend. Stop it and copy the entire volume. For Web-managed selection, explicitly set `CAPSWRITER_MODEL_TYPE=`, recreate the container, select the model in settings, save and restart.
5. For [split deployment](../inference-service.md) run `docker compose -f compose.inference.yml up -d --build` to update both services. The gateway provides only `whisper-1` for segmented HTTP requests.

## Standard model quantization and final pass

After selecting standard Transcribe 2, change only `CAPSWRITER_COHERE_QUANTIZATION` in `.env` and run `docker compose up -d capswriter-server`. A plain restart keeps the previous environment. The API model ID and client settings stay the same. Values are case insensitive and accept the aliases `q8`, `q6k` and `q4k`. [Benchmark results](../reports/experiments/cohere-quant-20261218/README.md)

| Value | Download | Suggested use |
| --- | ---: | --- |
| `q8_0` (default) | 2.31 GB | Ample VRAM, prioritize accuracy |
| `q6_k` | 1.80 GB | Save about 490 MiB of VRAM compared with Q8_0 |
| `q4_k` | 1.25 GB | Limited VRAM or CPU inference |

Each model volume keeps one managed ASR checkpoint. Startup verifies size and SHA-256 and reuses valid weights offline. Switching removes the previous managed weights before download. If the download fails, retry online or restore a backup. Invalid settings fail before removal. Runtime files, operator imports and external backups are separate. Check the selected `cohere-transcribe-2-*.gguf` filename with `docker compose logs capswriter-server` or check `capswriter-inferencer` logs in split mode.

`CAPSWRITER_COHERE_FINAL_SECONDS` accepts whole seconds from 0 through 64. Zero keeps live previews and merges segments for the final text. Recordings above the limit also use merging and retain the full audio duration. This setting leaves preview timing and HTTP file transcription unchanged.

The default 15 seconds limits additional computation and retained audio to 960,000 bytes per connection. Try `30` for frequent 20–30 second utterances, allowing 1,920,000 bytes. A server task accepts at most 64 seconds. CrispASR can still split the audio internally. Changing this limit reuses verified weights.

## Verify

With HTTP enabled, check the model in `/ready` and authenticated `/v1/models`. This example assumes the standard checkpoint in a single service and an exported HTTP API key.

```sh
curl --fail-with-body http://127.0.0.1:6017/v1/audio/transcriptions \
  -H "Authorization: Bearer $CAPSWRITER_HTTP_API_KEY" \
  -F file=@sample.wav -F model=cohere-transcribe-2.0 -F language=en \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

- The active Cohere ID and `whisper-1` use the same segmented path with native word starts when alignment succeeds. Segments with missing or incomplete alignment retain their text with start times spaced evenly over that segment. Subtitle timing there is approximate, and unmatched speech in overlaps may repeat. Requests cannot switch weights. Use `capswriter-crispasr` for native whole-file subtitles or distinct stereo channel labels. Isolated long files load a second copy of the model.
- Use `auto` or `ar de el en es fr it ja ko nl pl pt vi zh`. Auto detection does not report its chosen language. `verbatim` keeps fillers and repetitions. `clean` asks the model to remove them and can produce identical text. Leave HTTP `prompt` empty and omit `temperature` or set it to zero. WebSocket Qwen context is ignored.
- Enable live dictation preview on Windows. WebSocket audio produces segment previews during recording without word alignment. Within the configured limit the standard model decodes the whole utterance on release and replaces tentative words. Allow time for this final pass. Disable preview if the CPU falls behind. HTTP uploads return completed results and reject `stream=true`.

## Roll back

Restore the previous model selection, image and hardware settings, including any Web selection. For Musci, restore `qwen_asr` and its original `CAPSWRITER_QWEN_GGUF_SOURCE` to use CrispASR v0.8.55. Restore the saved model volume or allow a new download, recreate the service and verify a short recording using `whisper-1`.
