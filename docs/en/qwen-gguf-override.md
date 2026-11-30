# Optional community Qwen3-ASR GGUF

English · [繁體中文](../zh-TW/qwen-gguf-override.md)

CapsWriter V3 prioritizes Qwen3-ASR and maintains Fun-ASR-Nano as the low-latency option. Migrate old SenseVoice and Paraformer settings to `qwen_asr` or `fun_asr_nano`. Operators manage any existing legacy model files.

## Try Musci

For a Linux x86-64 deployment, set these values in the Compose `.env` and recreate the server container.

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

`musci-q4_k` is 1.49 GB and `musci-q8_0` is 2.51 GB. The aliases pin the revision and verify SHA-256. The model and CrispASR v0.8.55 are cached in `.qwen-overrides/` in the models volume and verified on subsequent starts. The 4.70 GB F16 file is available via its file URL. Clear `CAPSWRITER_QWEN_GGUF_SOURCE` and any custom SHA-256, then recreate the container to return to the standard Qwen3-ASR backend. [Musci publisher](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [Community quantizations](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

## Supply another checkpoint

- Set `CAPSWRITER_QWEN_GGUF_SOURCE` to the public HTTPS URL for a `.gguf` file. Hugging Face `blob` and `resolve` file links work. Use a commit SHA in place of `main` to pin the revision. First boot verifies the Hub's published LFS SHA-256 and size or the configured `CAPSWRITER_QWEN_GGUF_SHA256`. For other HTTPS hosts, provide the SHA-256. Change the revision URL or digest to select a new cached model.
- To use a local GGUF, mount or copy the file as `Qwen3-ASR/custom.gguf` inside the model volume and set `CAPSWRITER_QWEN_GGUF_SOURCE=local`. The first run still needs the CrispASR runtime.
- Supply a complete `qwen3asr` GGUF for CrispASR v0.8.55 with the audio encoder, projector, and decoder. For compatible safetensors checkpoints, run the tagged CrispASR converter outside the serving container and provide the resulting GGUF locally. Merge any LoRA weights into the corresponding base before conversion. Checkpoints that alter the tokenizer, audio preprocessing, or prompt format need individual testing. [CrispASR converter](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## Inference and validation

The override uses a separate CPU runtime with native Qwen language detection and a default temperature of zero. The container picks the accelerated runtime on CPUs with AVX2, FMA and F16C, and uses the compatible build on other x86-64 CPUs. Tune it with `CAPSWRITER_QWEN_GGUF_TEMPERATURE` and `CAPSWRITER_QWEN_GGUF_MAX_TOKENS`. The existing `CAPSWRITER_QWEN_PRESET`, ONNX, and Vulkan/CUDA settings configure the standard split Qwen backend.

Start with a short sentence. Then use the [ASR benchmark](asr-benchmark.md) on matched Taiwanese Mandarin, mixed Mandarin and English, and proper names to measure accuracy and latency. Measure release-to-text latency from the desktop for everyday dictation.
