# 選用 Qwen3-ASR 社群 GGUF

繁體中文 · [English](../en/qwen-gguf-override.md)

CapsWriter V4 支援 Qwen3-ASR、Fun-ASR-Nano 和 [Cohere Transcribe 2](cohere-transcribe-2.md)。請將 SenseVoice 和 Paraformer 的舊設定改為 `qwen_asr` 或 `fun_asr_nano`。Docker 伺服器準備選定模型時，會清除先前由下載器安裝的已停用權重。

## 用 Musci 覆寫

在 Intel Ventura 上，請依[原生伺服器指南](macos-intel-server.md)選擇 CPU 或 Radeon，並驗證任一固定版本的 Musci 模型。

在 Linux x86-64 容器的 Compose `.env` 設定以下變數，再重建 server 容器。

```dotenv
CAPSWRITER_SERVER_IMAGE=ghcr.io/df-wu/capswriter-offline-server:latest
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k
```

請使用更新後原始碼建置的伺服器映像。新版映像發布後，範例中的浮動標籤會指向含新模型設定的映像。拉取映像並重建服務，即可套用模型設定。

```sh
docker compose pull capswriter-server
docker compose up -d --force-recreate capswriter-server
docker compose logs capswriter-server
```

啟動紀錄應出現 `Qwen full GGUF override uses the CrispASR CPU backend`。啟用 HTTP API 的部署可再檢查 `/ready` 並送出一段語音。`/ready` 的模型名稱 `qwen_asr` 由兩條 Qwen 路徑共用。

使用更新後原始碼建置的映像時，`musci-q4_k` 會選用 `musci-asr-qwen-1019-q4_k-imatrix.gguf`（1.61 GB）。V3.0.1 快速上手指定的映像仍使用原本的 Q4_K 檔案（1.49 GB）。既有 Q4_K 部署升級後，首次啟動時需要連網下載新權重。若曾在 `CAPSWRITER_QWEN_GGUF_SHA256` 填入舊檔案的雜湊值，請清空該變數以採用新版本固定的雜湊值。

`musci-q8_0` 為 2.51 GB。兩種別名都固定下載版本並驗證 SHA-256。發布者的 4.70 GB F16 模型可貼檔案連結使用。[Musci 發布者](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [社群量化](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) · [CrispASR](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.55)

模型卷只存一套使用中的權重。沿用相同設定時，伺服器直接使用 `.qwen-overrides/` 中通過驗證的 GGUF。從 Q4_K 改用 Q8_0 時，會先移除 Q4_K，再下載 Q8_0。要切回官方 Qwen3-ASR，保留 `CAPSWRITER_MODEL_TYPE=qwen_asr`，清空 `.env` 裡的 GGUF 來源及 SHA-256，再重建伺服器容器。[官方 Qwen 設定與離線啟動條件](deployment.md#model-persistence-與-bootstrap-lock)

## 在 NVIDIA 執行 Musci

Linux amd64 的標準伺服器映像內含 CrispASR 所需的 CUDA 12 函式庫，同一個映像可用 CPU 或 CUDA 執行相容的完整 Qwen3-ASR GGUF。要用 NVIDIA 執行 Musci Q8_0，請在 Compose 的 `.env` 設定下列值。範例使用浮動標籤 `:latest`。若要固定版本，請沿用 V4.0.0 快速上手指定的映像。

```dotenv
CAPSWRITER_SERVER_IMAGE=ghcr.io/df-wu/capswriter-offline-server:latest
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0
CAPSWRITER_QWEN_GGUF_BACKEND=cuda
```

在已設定 NVIDIA Container Toolkit 的主機上，打開 `docker-compose.yml`，將 `capswriter-server` 下方 `BEGIN NVIDIA` 與 `END NVIDIA` 之間的設定取消註解，讓容器取得 GPU。接著拉取映像並重建服務。

```sh
docker compose pull capswriter-server
docker compose up -d --force-recreate capswriter-server
```

若使用 Portainer 的 Docker Standalone Stack，請在 Stack 的 Compose 檔啟用相同的 NVIDIA 區塊，在 **Environment variables** 填入上述四個變數，並在重新部署時啟用拉取映像。第一次啟動會把選定的 GGUF 和 CrispASR 執行檔下載到模型卷。

WebSocket 聽寫和選用的 HTTP 轉錄 API 都使用啟動時選定的權重。中英混說時，客戶端語言選「自動偵測」。要換權重，修改來源並重建伺服器容器即可。要用 CPU 跑同一套權重，把後端改為 `cpu`，並在純 CPU 主機上註解掉 NVIDIA 裝置區塊。

若希望閒置五分鐘後釋放顯存，設定 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300`。預設值 `0` 會讓模型常駐。[伺服器部署指南](deployment.md#閒置時釋放模型顯存)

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

**從網址下載。** 將 `CAPSWRITER_QWEN_GGUF_SOURCE` 設為公開的 HTTPS `.gguf` 檔案連結。Hugging Face 支援 `blob` 和 `resolve` 連結，可把 `main` 換成模型的 commit SHA 來固定版本。首次啟動會使用 Hub 的 LFS 檔案 SHA-256 和檔案大小，或採用你填的 `CAPSWRITER_QWEN_GGUF_SHA256`。其他 HTTPS 來源請同時提供 SHA-256。更新模型時，請改用新版本連結或新的雜湊。

**匯入本機檔案。** 設定 `CAPSWRITER_QWEN_GGUF_SOURCE=local`。第一次匯入可執行下列 Compose 指令，將範例路徑換成你的 GGUF 檔。請保留手上的原檔，並將它的 SHA-256 填入 `CAPSWRITER_QWEN_GGUF_SHA256`，供啟動時驗證。若目的地已有權重，匯入指令會停止。

```sh
docker compose run --rm --no-deps -T --entrypoint sh capswriter-server -ec '
  tmp=$(mktemp /app/model-imports/.incoming.XXXXXX)
  trap "rm -f $tmp" EXIT
  cat > "$tmp"
  ln "$tmp" /app/model-imports/custom.gguf
' < /absolute/path/to/custom.gguf
docker compose up -d --force-recreate capswriter-server
```

伺服器會將匯入的檔案複製到 `/app/models/Qwen3-ASR/custom.gguf` 供辨識使用。匯入卷內的原檔會保留，下次選回 `local` 時可再使用。第一次使用完整 GGUF 仍需取得 CrispASR 執行檔。

升級舊部署時，若 `Qwen3-ASR/custom.gguf` 原本放在模型卷，切換到其他模型會先將它移到 `/app/model-imports/custom.gguf`。如果兩個位置已存有不同內容，請先將兩份檔案各自備份到卷外，處理同名衝突後再重啟。若原先是從主機直接掛載單一 GGUF 到使用中的路徑，切換前先解除該掛載。使用 `docker run` 時，請將可寫入且持久的目錄或 named volume 掛到 `/app/model-imports`，讓自備權重能跨容器保留。

**從 safetensors 轉檔。** 可載入的模型是 CrispASR v0.8.55 支援的完整 `qwen3asr` GGUF，包含音訊編碼器、投影器與文字解碼器。若發布者提供相容的 safetensors checkpoint，可在容器外以固定版本的 CrispASR 工具轉換，再匯入 GGUF。LoRA 權重需要先與對應基底合併。改過 tokenizer、音訊前處理或推論模板的模型仍需各自驗證。[CrispASR 轉檔工具](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/models/convert-qwen3-asr-to-gguf.py)

```bash
python models/convert-qwen3-asr-to-gguf.py --input /path/to/checkpoint --output /path/to/custom.gguf
```

## 推論與驗收

完整 GGUF 預設使用 Qwen 自行判斷語言及 temperature 0。使用預設 CPU 後端時，容器在支援 AVX2、FMA 和 F16C 的 CPU 選用加速版執行檔，其他 x86-64 CPU 則選相容版。可用 `CAPSWRITER_QWEN_GGUF_TEMPERATURE` 和 `CAPSWRITER_QWEN_GGUF_MAX_TOKENS` 調整解碼參數。既有 `CAPSWRITER_QWEN_PRESET` 和 ONNX 設定用於預設的分離式 Qwen 後端。

先跑一次短句，再用 [ASR 評測工具](asr-benchmark.md) 比較同一組臺灣華語、中英混說與專名的準確率及延遲。日常聽寫的放鍵到上屏延遲要用桌面端測量。

### 重跑容器驗收

準備一段已知內容的短 WAV，並選一句預期會出現在逐字稿裡的文字。從 `fork-v4.0.0` 專案目錄下載對應映像，將路徑與文字換成自己的測試資料。

```sh
image="ghcr.io/df-wu/capswriter-offline-server:sha-$(git rev-parse HEAD)"
docker pull "$image"
sh docker/server/tests/smoke_musci.sh "$image" /path/to/hours.wav '下午五点'
```

第一次用新的 Docker volume 下載模型，需可連線至 Hugging Face 與 GitHub。腳本等到 WebSocket 握手和 HTTP readiness 都成功，再驗證 `json`、`text` 和 `verbose_json` 均包含指定文字。第二次建立容器時沿用同一個 volume，並使用 `--network none`，在容器內重跑全部檢查。兩輪皆通過才結束為 0。測試使用容器內的 loopback，結束時會移除自己的容器與測試卷。 [同機辨識結果](asr-benchmark.md#axolotl-實測)

2026-12-01 在 Linux 主機 `axolotl` 以專案的 server Dockerfile 建置映像，兩輪均通過。要重現相同輸入，下載下方固定版本的華語 MP3，以 `ffmpeg -i zh.mp3 -ac 1 -ar 16000 hours.wav` 轉成 WAV。六次回應皆含 `九点`，冷啟動驗證了 1,490,915,200 位元組的 Musci Q4_K，另一次把模型卷掛為唯讀的離線驗收也能完成轉錄。[驗收音檔](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/3847d57b6bdf2dd8875cb1508d2af43d80a16bf7/example/zh.mp3)
