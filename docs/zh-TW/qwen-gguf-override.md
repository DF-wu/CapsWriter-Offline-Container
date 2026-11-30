# 選用 Qwen3-ASR 社群 GGUF

繁體中文 · [English](../en/qwen-gguf-override.md)

CapsWriter V3 優先維護 Qwen3-ASR，並持續維護低延遲的 Fun-ASR-Nano。SenseVoice 和 Paraformer 的舊設定須改成 `qwen_asr` 或 `fun_asr_nano`。已有的舊模型檔由使用者自行管理。

## 用 Musci 覆寫

在 Linux x86-64 容器的 Compose `.env` 設定以下兩行，再重建 server 容器。

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

`musci-q4_k` 為 1.49 GB，`musci-q8_0` 為 2.51 GB。兩種別名會固定下載版本、驗證 SHA-256，並和 CrispASR v0.8.55 一起存入 models volume 的 `.qwen-overrides/`。後續啟動驗證快取後直接使用。發布者的 4.70 GB F16 檔可貼檔案連結使用。清空 `CAPSWRITER_QWEN_GGUF_SOURCE` 和自行填的 SHA-256，再重建容器即可用回官方 Qwen3-ASR 路徑。[Musci 發布者](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [社群量化](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

## 換成其他衍生模型

- 將 `CAPSWRITER_QWEN_GGUF_SOURCE` 設為公開的 HTTPS `.gguf` 檔案連結。Hugging Face 支援 `blob` 和 `resolve` 連結。建議把 `main` 換成模型的 commit SHA。首次啟動會使用 Hub 的 LFS 檔案 SHA-256 和檔案大小，或採用你填的 `CAPSWRITER_QWEN_GGUF_SHA256`。其他開源平台請同時提供 SHA-256。使用相同 URL 會沿用現有快取，更新模型時請改用新版本連結或新雜湊。
- 也可把 GGUF 放在容器模型卷的 `Qwen3-ASR/custom.gguf`，設 `CAPSWRITER_QWEN_GGUF_SOURCE=local`。這可用於自行轉檔或事先備妥的權重。首次使用仍需取得 CrispASR 執行檔。
- 可載入的模型是 CrispASR v0.8.55 支援的完整 `qwen3asr` GGUF，包含音訊編碼器、投影器與文字解碼器。若發布者提供完整 safetensors checkpoint，可在容器外以固定版本的 CrispASR 轉檔工具試轉，再放到本機路徑。LoRA 權重需要先與對應基底合併。改過 tokenizer、音訊前處理或推論模板的模型仍需各自驗證。[CrispASR 轉檔工具](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## 推論與驗收

覆寫走獨立 CPU 執行路徑。CPU 支援 AVX2、FMA 和 F16C 時，容器會選用加速版執行檔，其他 x86-64 CPU 則選相容版。預設使用 Qwen 自行判斷語言及 temperature 0。可用 `CAPSWRITER_QWEN_GGUF_TEMPERATURE` 和 `CAPSWRITER_QWEN_GGUF_MAX_TOKENS` 調整。既有 `CAPSWRITER_QWEN_PRESET`、ONNX 和 Vulkan／CUDA 選項用於預設的分離式 Qwen 後端。

先跑一次短句，再用 [ASR 評測工具](asr-benchmark.md) 比較同一組臺灣華語、中英混說與專名的準確率及延遲。日常聽寫的放鍵到上屏延遲要用桌面端測量。
