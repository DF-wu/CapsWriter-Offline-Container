# CapsWriter Server 與 Inferencer 分開執行

CapsWriter Server 提供桌面的 WebSocket `6016` 與選用的 HTTP `6017`。它解碼上傳檔案、排程 PCM 片段、合併重疊結果，並產生逐字稿與字幕。Inferencer 持有權重，負責片段辨識、檔案強制對齊與模型標點。兩個程序可獨立重啟，CapsWriter Server 會用同一端點處理下一筆工作。

## 啟動兩個服務

在 `.env` 設定 `CAPSWRITER_INFERENCE_KEY` 為隨機權杖，例如 `openssl rand -hex 32` 的輸出。若要啟用 Web Console、CLI／TUI 或其他 HTTP 呼叫，另設定 `CAPSWRITER_HTTP_API_ENABLE=true` 與獨立的 `CAPSWRITER_HTTP_API_KEY`。

```sh
docker compose -f compose.inference.yml up -d --build
docker compose -f compose.inference.yml ps
```

兩個服務使用同一份映像，模型卷只掛到 Inferencer。範例預設以 CPU 執行，推論埠只在 Compose 網路中使用。`CAPSWRITER_MODEL_TYPE` 可選 `qwen_asr`、`fun_asr_nano`、`cohere-transcribe-2.0` 或 `cohere-transcribe-2.0-nano`。選 Qwen 時可搭配 `CAPSWRITER_QWEN_GGUF_SOURCE=musci-q4_k`。切換模型時對整個 Compose 專案執行上方指令，讓兩個服務的語言驗證及狀態顯示一致。模型常駐於 Inferencer，可單獨停止它來釋放資源。

[Cohere Transcribe 2](zh-TW/cohere-transcribe-2.md) 的 `CAPSWRITER_COHERE_BACKEND` 與 `CAPSWRITER_COHERE_TRANSCRIPT_MODE` 只需設在 Inferencer。標準版由 Inferencer 讀取 `CAPSWRITER_COHERE_QUANTIZATION`（預設 `q6_k`，另有 `q8_0`、`q4_k`），啟動時只保留所選受管權重。Server 讀取 `CAPSWRITER_COHERE_FINAL_SECONDS`（預設 15，0 關閉整句重辨，最大 64）。兩項都可在同一份 `.env` 設定。使用 v4 Compose 時，Cohere 的 `cuda` 選項會自動為 Inferencer 保留 NVIDIA GPU，Server 不掛載 GPU。主機須配置 NVIDIA Container Toolkit，硬體選項保留 `auto`。分離部署仍須設定共用的 `CAPSWRITER_INFERENCE_KEY`。

HTTP 啟用時，CapsWriter Server 的 `/ready` 以 `checks.inferencer_ready` 回報推論服務狀態。若推論服務暫停，整體 readiness 回 `503`，工作依現有錯誤格式結束。Inferencer 再次可用時，新工作會重新連線。每次呼叫使用 `CAPSWRITER_INFERENCE_TIMEOUT` 作為網路逾時，預設 310 秒。

Inferencer 的單次辨識（含對齊）或標點處理超過 `CAPSWRITER_INFERENCE_OPERATION_TIMEOUT`（預設 300 秒）時，程序會退出。Compose 會自動重啟服務並重新載入模型。從原始碼啟動時，請使用程序管理工具自動重啟。逾時的請求須重新送出。

V4 分離部署使用片段介面，HTTP 模型清單只提供 `whisper-1`。需要 `capswriter-crispasr` 整檔轉錄或雙聲道講者標記時，請在單服務部署中使用完整 GGUF。

原單服務部署可用 `docker compose up -d` 啟動。若已有符合下節契約的推論服務，將 `CAPSWRITER_INFERENCE_URL` 設為該服務的 HTTP(S) origin，再執行 `docker compose -f compose.inference.yml up -d --build capswriter-server`。兩邊使用相同的 `CAPSWRITER_INFERENCE_KEY`。

從原始碼分開啟動時，在模型機準備既有引擎所需的權重與依賴，再執行 `python -m fork_server.inference_service`。預設綁定 `127.0.0.1:6018`，可用 `CAPSWRITER_INFERENCE_BIND` 和 `CAPSWRITER_INFERENCE_PORT` 設定。在另一個程序放入 `CAPSWRITER_INFERENCE_URL` 與 `CAPSWRITER_INFERENCE_KEY` 後，執行 `python start_server_docker.py`。跨主機傳輸音訊請使用私有網路或經 TLS 的代理。

## 替換後端的介面

任何符合下列 `/internal/v1` 介面的服務，都可以作為 `CAPSWRITER_INFERENCE_URL` 的目標。所有路徑都用 `Authorization: Bearer <key>`。POST 以 JSON 傳送，單筆 JSON 上限 6 MiB。現有 CapsWriter Inferencer 可用原本的模型工廠選擇後端。第三方服務可透過自己的轉接器實作這份介面。

| 路徑 | 契約 |
| --- | --- |
| `GET /internal/v1/ready` | 模型可處理請求時回 `200` 及 `{"status":"ok"}`。 |
| `POST /internal/v1/recognize` | `pcm` 是 base64 編碼的 16 kHz、單聲道 little-endian float32 PCM，最多 64 秒。`source` 為 `mic` 或 `file`，`context` 和 `language` 沿用現有提示語意，`log_transcript` 控制辨識的逐字稿與提示日誌。回 `text`、`tokens` 和 `timestamps`。時間碼為相對片段起點的秒數，和 token 一一對應。無時間碼時，兩個陣列均為空。 |
| `POST /internal/v1/punctuate` | 接收及回傳 `{"text":"…"}`。若後端的辨識文字已含標點，回傳原文。 |

一次呼叫處理一個片段。CapsWriter Server 管理工作身分、重疊區段、定稿和對外的字幕格式。日後能在這條私有介面增加獨立的串流版本，讓支援串流的後端處理錄音中預覽。
