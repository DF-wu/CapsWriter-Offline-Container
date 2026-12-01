# 選用 Qwen3-ASR 社群 GGUF

繁體中文 · [English](../en/qwen-gguf-override.md)

CapsWriter V3 優先維護 Qwen3-ASR，並持續維護低延遲的 Fun-ASR-Nano。SenseVoice 和 Paraformer 的舊設定須改成 `qwen_asr` 或 `fun_asr_nano`。已有的舊模型檔由使用者自行管理。

## 用 Musci 覆寫

在 Linux x86-64 容器的 Compose `.env` 設定以下兩行，再重建 server 容器。

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

在 V3 分支測試時，從該分支根目錄建置映像，並在同一份 `.env` 指定 `CAPSWRITER_SERVER_IMAGE=capswriter-server:v3-local`，以免啟動到先前發行的版本。

```sh
docker build -f docker/server/Dockerfile -t capswriter-server:v3-local .
docker compose up -d --force-recreate capswriter-server
docker compose logs capswriter-server
```

啟動紀錄應出現 `Qwen full GGUF override uses the CrispASR CPU backend`。啟用 HTTP API 的部署可再檢查 `/ready` 並送出一段語音。`/ready` 的模型名稱 `qwen_asr` 由兩條 Qwen 路徑共用。

`musci-q4_k` 為 1.49 GB，`musci-q8_0` 為 2.51 GB。兩種別名會固定下載版本、驗證 SHA-256，並和 CrispASR v0.8.55 一起存入 models volume 的 `.qwen-overrides/`。後續啟動驗證快取後直接使用。發布者的 4.70 GB F16 檔可貼檔案連結使用。清空 `CAPSWRITER_QWEN_GGUF_SOURCE` 和自行填的 SHA-256，再重建容器即可用回官方 Qwen3-ASR 路徑。[Musci 發布者](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [社群量化](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

## 在 NVIDIA 執行 Musci

使用包含 CUDA 選項的專案版本，先依上方指令建置 server 基底映像，再建置 CUDA 12 版本。

```sh
docker build -f docker/server/Dockerfile.musci-cuda --build-arg BASE_IMAGE=capswriter-server:v3-local -t capswriter-server:musci-cuda .
```

在 `docker-compose.yml` 啟用 NVIDIA 裝置區塊，並在 `.env` 設定下列值。此範例使用 Q8_0，閒置五分鐘後釋放模型顯存。

```dotenv
CAPSWRITER_SERVER_IMAGE=capswriter-server:musci-cuda
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0
CAPSWRITER_QWEN_GGUF_BACKEND=cuda
CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300
```

執行 `docker compose up -d --force-recreate capswriter-server` 套用。中英混說時，客戶端語言選「自動偵測」。若希望模型一直常駐，把 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS` 設為 `0`。[伺服器部署指南](deployment.md#閒置時釋放模型顯存)

### 驗證閒置卸載與喚醒

在測試部署啟用 HTTP API，準備一段有中英文的短 WAV。以下指令使用 Bash，假設金鑰已存於 `CAPSWRITER_HTTP_API_KEY`，服務在本機預設埠。送出時省略 `language`，讓模型自動偵測。

```bash
probe() {
  curl -fsS -H "Authorization: Bearer ${CAPSWRITER_HTTP_API_KEY}" \
    -F model=whisper-1 -F 'file=@mixed.wav' -w '\n%{time_total}s\n' \
    http://127.0.0.1:6017/v1/audio/transcriptions
}
```

1. 設 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` 並重建服務，執行 `probe`。在主機執行 `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv`，記下 CrispASR 的 PID 與顯存。閒置逾五秒再查，同一個 PID 應仍在。再執行一次 `probe`，記錄暖機耗時。
2. 改設 `5` 並重建服務。執行 `probe`，核對逐字稿含有兩種語言。停止送音訊，直到 CrispASR 的 PID 從 GPU 程序清單消失。這時連續查詢 `curl -fsS http://127.0.0.1:6017/ready`，應持續就緒且未出現新的 CrispASR PID。
3. 同時送兩筆請求（分別在兩個終端執行 `probe`）。兩筆都應成功，主機上只會出現一個新模型程序。下一次閒置後，這個 PID 也應消失。若調低過 `CAPSWRITER_HTTP_API_TASK_TIMEOUT`，須把排隊、載入與推論時間一起算入。

2026-12-01 在 Evergarden 的 RTX 3080（10 GiB），使用 Musci Q8_0 自動辨識同一段 4.03 秒中英混說錄音。閒置設為 3 秒後，CrispASR 釋放了轉錄後佔用的 3,796 MiB（3.71 GiB）顯存。連續三次重新載入後，從送出請求到收到逐字稿耗時 1.44、1.45、1.55 秒。暖機請求中位數為 0.20 秒，換算喚醒的額外等待約 1.25 秒。休眠時同時送兩筆，分別在 1.41 與 1.55 秒完成。另一次從新容器啟動到 `/ready` 花了 3.80 秒，使用已快取的模型與原生執行檔。 [逐次量測與測試環境](../reports/evergarden-musci-q8-idle.json) · [ASCEND, CC BY-SA 4.0](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424)

## 換成其他衍生模型

- 將 `CAPSWRITER_QWEN_GGUF_SOURCE` 設為公開的 HTTPS `.gguf` 檔案連結。Hugging Face 支援 `blob` 和 `resolve` 連結。建議把 `main` 換成模型的 commit SHA。首次啟動會使用 Hub 的 LFS 檔案 SHA-256 和檔案大小，或採用你填的 `CAPSWRITER_QWEN_GGUF_SHA256`。其他開源平台請同時提供 SHA-256。使用相同 URL 會沿用現有快取，更新模型時請改用新版本連結或新雜湊。
- 也可把 GGUF 放在容器模型卷的 `Qwen3-ASR/custom.gguf`，設 `CAPSWRITER_QWEN_GGUF_SOURCE=local`。這可用於自行轉檔或事先備妥的權重。首次使用仍需取得 CrispASR 執行檔。
- 可載入的模型是 CrispASR v0.8.55 支援的完整 `qwen3asr` GGUF，包含音訊編碼器、投影器與文字解碼器。若發布者提供完整 safetensors checkpoint，可在容器外以固定版本的 CrispASR 轉檔工具試轉，再放到本機路徑。LoRA 權重需要先與對應基底合併。改過 tokenizer、音訊前處理或推論模板的模型仍需各自驗證。[CrispASR 轉檔工具](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## 推論與驗收

完整 GGUF 預設使用 Qwen 自行判斷語言及 temperature 0。使用預設 CPU 後端時，容器在支援 AVX2、FMA 和 F16C 的 CPU 選用加速版執行檔，其他 x86-64 CPU 則選相容版。可用 `CAPSWRITER_QWEN_GGUF_TEMPERATURE` 和 `CAPSWRITER_QWEN_GGUF_MAX_TOKENS` 調整解碼參數。既有 `CAPSWRITER_QWEN_PRESET` 和 ONNX 設定用於預設的分離式 Qwen 後端。

先跑一次短句，再用 [ASR 評測工具](asr-benchmark.md) 比較同一組臺灣華語、中英混說與專名的準確率及延遲。日常聽寫的放鍵到上屏延遲要用桌面端測量。

### 重跑容器驗收

準備上述本機 V3 映像、一段已知內容的短 WAV，並選一句預期會出現在輸出裡的文字。從專案根目錄執行下列指令，將路徑與文字換成自己的測試資料。

```sh
sh docker/server/tests/smoke_musci.sh capswriter-server:v3-local /path/to/hours.wav '下午五点'
```

第一次用新的 Docker volume 下載模型，需可連線至 Hugging Face 與 GitHub。腳本等到 WebSocket 握手和 HTTP readiness 都成功，再驗證 `json`、`text` 和 `verbose_json` 均包含指定文字。第二次建立容器時沿用同一個 volume，並使用 `--network none`，在容器內重跑全部檢查。兩輪皆通過才結束為 0。測試使用容器內的 loopback，結束時會移除自己的容器與測試卷。 [同機辨識結果](asr-benchmark.md#axolotl-實測)

2026-12-01 在 Linux 主機 `axolotl` 以專案的 server Dockerfile 建置映像，兩輪均通過。要重現相同輸入，下載下方固定版本的華語 MP3，以 `ffmpeg -i zh.mp3 -ac 1 -ar 16000 hours.wav` 轉成 WAV。六次回應皆含 `九点`，冷啟動驗證了 1,490,915,200 位元組的 Musci Q4_K，另一次把模型卷掛為唯讀的離線驗收也能完成轉錄。[驗收音檔](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/zh.mp3)
