# CapsWriter V4 系統架構

[文件首頁](README.md) · [English](../en/architecture.md) · [快速上手](getting-started.md) · [V3 → V4 升級指南](migration-v3-to-v4.md)

桌面用戶端負責收音，並把辨識結果送到使用者原先輸入的視窗。語音辨識在伺服器執行。兩者可以放在同一台 Windows 電腦，也可以讓桌面連到另一台 GPU 主機。開啟伺服器的 HTTP API 後，瀏覽器與腳本也能共用同一套模型。

## 用戶端與網路邊界

```mermaid
flowchart TB
    accTitle: 用戶端連線與伺服器程序
    accDescr: 桌面使用 WebSocket，瀏覽器、終端機與 SDK 使用 HTTP，兩條路徑共用一個辨識子程序。
    desktop["桌面端"] -->|PCM| ws["WebSocket<br/>6016"]
    web["選用獨立網頁<br/>8080"] -->|網頁| browser["瀏覽器"]
    browser --> http["HTTP API + Web<br/>6017"]
    tools["CLI／TUI<br/>SDK"] --> http
    ws --> tasks["任務佇列"]
    http --> tasks
    tasks --> worker["辨識子程序"]
```

| 入口 | 音訊如何送到伺服器 | 使用者在哪裡取得結果 |
|---|---|---|
| 桌面用戶端 | 以全域快捷鍵收音，或將媒體檔拖到用戶端。透過 WebSocket 傳送 PCM 音訊。 | 將聽寫結果輸入或貼到目標視窗、從系統匣取回文字，或在原始媒體檔旁取得逐字稿與字幕。[桌面操作](usage.md) |
| Web Console | HTTP 伺服器在 6017 提供網頁，也可另用 Nginx 部署。**瀏覽器**錄音或選檔後，直接上傳到設定的 API 位址。 | 可校稿並下載文字、保留原始回應，也能從該瀏覽器的歷史紀錄重開一筆逐字稿。[Web 指南](web-console.md) |
| CLI／TUI | CLI 可從命令列上傳單檔或批次檔案。TUI 可選檔或錄音。兩者皆使用 HTTP。 | CLI 可寫到標準輸出或指定檔案。TUI 可用鍵盤檢視、儲存結果。[CLI](cli-client.md) · [TUI](tui.md) |
| OpenAI SDK／curl | 以 multipart 上傳到 `POST /v1/audio/transcriptions`。API 中的模型名稱 `whisper-1` 對應伺服器實際選定的辨識引擎。 | 每筆請求回傳一份完整的 JSON、verbose JSON、純文字、SRT 或 VTT。[HTTP API](openai-api.md) |

Compose 預設只將主機連接埠發布在 loopback。啟用 HTTP API 即提供整合工作臺。若在另一台電腦開啟網頁，API 位址必須從那台電腦可達，伺服器也要允許該網頁的來源。原生 WebSocket 有獨立的存取邊界。HTTP Bearer 權杖只保護 HTTP 路由。跨主機使用桌面端時，可走受信任網路或具身分驗證的通道。[部署指南](deployment.md) · [Compose 設定](../compose.md)

## 一段語音如何成為逐字稿

**桌面聽寫。** 按下快捷鍵時開始錄音，在 Windows 也會記下前景視窗的身分。當次錄音會持有收音裝置的使用權，直到送出或取消。用戶端以 JSON 訊框傳送工作識別碼及 base64 編碼的 16 kHz 單聲道 float32 PCM，放開快捷鍵時送出結束標記。收音溢位或連線中斷會取消未完成的錄音，重新連線後可進行下一次聽寫。用戶端在輸出前套用已啟用的熱詞與替換規則。若使用者已切換視窗，可從系統匣複製結果。啟用 LLM 角色時，角色可將文字及設定的上下文送往其供應者潤稿。[錄音器](../../core/client/audio/recorder.py) · [結果處理](../../core/client/output/result_processor.py) · [LLM 角色](usage.md)

**桌面轉錄檔案。** 用戶端在本機用 FFmpeg 解碼媒體，再透過 WebSocket 傳送音訊。上傳期間會同時接收辨識結果，音訊送完後有等待最終結果的期限。用戶端依輸出設定把檔案寫在媒體旁，保留的時間資料可用來將訂正後的文字重新製成字幕。[檔案轉錄](../../core/client/transcribe/file_transcriber.py) · [輸出檔案](../../core/client/transcribe/result_handler.py)

**HTTP 轉錄。** API 取得請求處理名額、驗證上傳表單，並在伺服器上以 FFmpeg 解碼。它將 PCM 切為帶有重疊區段的任務，以內部產生的連線識別碼關聯等待中的 HTTP 請求，直接放入與 WebSocket 共用的輸入佇列。結果路由器會將最終結果交給等待中的 HTTP 請求，桌面工作的結果則從原來的 WebSocket 連線送回。[HTTP 任務路由](../../fork_server/http_api/task_router.py) · [結果派送](../../fork_server/http_api/ws_send_with_http.py)

```mermaid
sequenceDiagram
    accTitle: 從上傳媒體到回傳逐字稿
    accDescr: HTTP API 將解碼後的音訊任務直接交給辨識子程序，等待對應的最終結果。
    participant API as HTTP API
    participant Worker as 辨識子程序
    Note over API: 接收媒體<br/>由 FFmpeg 解碼
    loop 逐段處理
        API->>Worker: 音訊進入佇列
        Worker->>Worker: 辨識片段<br/>合併重疊文字
        Worker-->>API: 結果進入佇列
    end
    Note over API: 找出對應請求<br/>回傳逐字稿
```

子程序用 **（連線識別碼、任務識別碼）** 區分工作。同一筆錄音內的片段依序處理，不同工作間則輪流取出片段。管線會合併重疊的文字或帶時間碼的 token，最後完成文字格式化。檔案轉錄若缺少引擎時間碼，可再呼叫強制對齊器。最終仍沒有帶時間的 token 時，管線可依音訊長度平均分配字元時間，因此字幕時間碼可能是估值。中英混說可將語言留空或選自動偵測。verbose JSON 的 `language` 欄位記錄該筆請求的語言設定。[辨識管線](../../core/server/worker/pipeline.py) · [語言與時間碼](openai-api.md)

## 啟動流程與模型生命週期

| 部署方式 | 伺服器如何準備就緒 |
|---|---|
| Windows 完整套件 | 啟動器會補齊使用者設定檔、讀取原生設定，再以本機已安裝的權重啟動辨識子程序。啟用 HTTP API 時，會一併啟動 HTTP 服務。純用戶端套件可連到既有伺服器。[原生啟動器](../../start_server_universal.py) |
| Docker 伺服器 | 入口腳本先解析儲存的設定與環境變數、選定後端，再驗證或安裝模型與執行庫。分離式模型使用 GPU 時，會在對外服務前試建引擎。支援 CPU 回退的模式若 GPU 準備失敗，會重新準備並測試 CPU 後端。明確選用 Tesla P4 CUDA 或完整 GGUF CUDA 時，須具備相符的裝置與執行庫。[入口腳本](../../docker/server/entrypoint.sh) · [後端選擇](deployment.md) |

主程序先啟動辨識子程序，等模型初始化完成，再開啟 WebSocket。HTTP 模式下，FastAPI／Uvicorn 與 WebSocket 共用主程序的事件迴圈。任一服務結束，主程序就會停止另一個監聽器並清理子程序。[服務啟動](../../fork_server/bootstrap.py) · [程序管理](../../core/server/worker/process_manager.py)

| 模型選擇 | 實際執行方式 |
|---|---|
| 官方 Qwen3-ASR，預設 | 設定 `CAPSWRITER_MODEL_TYPE=qwen_asr`，GGUF 來源與雜湊留空。一套權重包含兩個 ONNX 編碼器檔與一個 GGUF 解碼器。Qwen preset 控制各階段使用的硬體。 |
| Fun-ASR-Nano | 設定 `CAPSWRITER_MODEL_TYPE=fun_asr_nano`。低延遲辨識路徑使用 ONNX 編碼器／轉接器、CTC 階段、GGUF 解碼器與詞表。 |
| 完整 Qwen GGUF，含 Musci Q4_K 與 Q8_0 | 以 `CAPSWRITER_QWEN_GGUF_SOURCE` 指定來源。辨識子程序透過轉接器管理私有的 CrispASR 程序。標準伺服器映像預設使用 CPU。開放 NVIDIA 裝置並設定 `CAPSWRITER_QWEN_GGUF_BACKEND=cuda` 即可在 GPU 推論。[GGUF 部署](qwen-gguf-override.md) |
| [Cohere Transcribe 2](cohere-transcribe-2.md) | Linux amd64 容器透過 CrispASR 的 `cohere_v2` 執行 CPU 或 CUDA 推論。標準版預設 Q6_K。 |

**磁碟。** Docker 在 `/app/models` 只保留選定的一套受管 ASR 權重。切換時先清除上一套，再下載新模型。若選定的檔案驗證相符且本機已有相應執行庫，即可離線啟動。下載中斷後，須等同一選擇重試成功才可提供服務。使用者自備的 GGUF 保存在獨立的匯入卷。若要同時提供不同模型，每個伺服器應使用自己的活動模型卷。[模型儲存](deployment.md) · [權重準備](../../docker/server/download_models.py)

**記憶體與顯存。** 模型預設會常駐。將 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS` 設為正數後，工作佇列清空並達到指定閒置時間，子程序便釋放模型資源。磁碟上的選定權重會保留。下一筆音訊到來時重新載入，喚醒時間也會計入該筆請求的期限。[閒置卸載與 GPU 實測](qwen-gguf-override.md)

## 容量、故障與觀測

| 邊界 | 使用者與維運者會看到什麼 |
|---|---|
| WebSocket 入口 | 每條連線同時接受一個音訊串流，並限制連線數、訊框大小與累計音訊長度。工作佇列已滿時，上游會等待。讀取緩慢的用戶端也有獨立的輸出緩衝上限。[WebSocket 入口](../../core/server/connection/ws_recv.py) |
| HTTP 請求 | 預設可同時處理兩筆上傳或解碼，另容許四筆等待。超過容量回傳 `429`。預設 600 秒的期限涵蓋排隊、解碼、推論與完成回應。請求取消後才抵達的結果會被丟棄。[HTTP 限制](openai-api.md) |
| 程序之間 | 輸入佇列、子程序內的排程緩衝、輸出佇列各最多八筆。單一工作片段最多攜帶含重疊部分在內的 64 秒 PCM。主程序監控同步推論，若原生呼叫卡住，會停止工作程序，交由部署環境的監督機制復原。[佇列上限](../../core/server/queue_limits.py) · [工作排程](../../core/server/worker/task_handler.py) |
| 健康與就緒 | `/health` 確認 HTTP 程序有回應。`/ready` 檢查結果路由器、辨識子程序與 FFmpeg。查詢就緒狀態會讓已卸載的模型繼續休眠。要驗證第一次喚醒及整條辨識路徑，可送入已知內容的錄音。[就緒檢查](../../fork_server/http_api/readiness.py) · [疑難排解](troubleshooting.md) |

## 設定、持久資料與隱私

| 資料歸屬 | 內容與可見範圍 |
|---|---|
| Windows 安裝目錄與個人設定檔 | `user/` 保存 Python 設定覆寫、個人熱詞與 LLM 角色。桌面設定視窗將日常偏好存在使用者設定檔。日記、錄音及轉錄檔是否保留，由用戶端選項決定。發行 ZIP 會排除 `user/`。[升級與個人設定](user-config.md) |
| Docker 卷 | `/app/models` 保存活動權重與執行庫快取，`/app/model-imports` 保存自備 GGUF，`/app/logs` 與 `/app/settings` 分別保存日誌與伺服器設定。Compose 將操作者提供的 `hot-server.txt` 唯讀掛入，供支援熱詞提示的引擎讀取。[卷定義](../../docker-compose.yml) |
| 伺服器設定 | 可管理的日常欄位以明確指定的環境變數優先，其次是已儲存的 JSON 與預設值。Compose 欄位明確留空，可交由已存設定決定。遠端管理須啟用 HTTP API 並配置權杖。Web／TUI 會顯示下次啟動值，儲存時用修訂版本偵測同時編輯。[設定與優先順序](../settings.md) |
| 瀏覽器與終端機 | Web 偏好與最多 20 筆含原始回應的明文逐字稿歷史，保存在該瀏覽器的本機儲存空間。頁面輸入的權杖只放在記憶體。TUI 的麥克風上傳失敗時，可在本次執行中用暫存音檔重試，正常結束時會清除錄音。[Web 儲存](web-console.md) · [TUI 儲存](tui.md) |

HTTP 轉錄預設關閉逐字稿與提示文字的日誌記錄。桌面 WebSocket 工作依自己的輸出設定處理。若將權杖寫進靜態 Web 設定，每位能載入頁面的人都能取得該值。桌面 LLM 角色另有自己的端點和認證，啟用後可將辨識文字送至 ASR 伺服器以外的服務。[HTTP 隱私](openai-api.md) · [Web 權杖](web-console.md) · [桌面角色](usage.md)

## 建置、測試與發布

| 階段 | 產出與使用方式 |
|---|---|
| PR 合併前檢查 | CI 驗證原始碼、Compose 設定、HTTP 介面契約、程序生命週期與 TUI。可攜性流程在 Windows 和 Linux 測試，並建置兩種 Windows x64 ZIP。[CI](../../.github/workflows/ci.yml) · [可攜性測試](../../.github/workflows/portability.yml) |
| Linux 容器映像 | 伺服器與 Web Console 各有一條流程從 `master` 建置 `linux/amd64` 映像。兩者各自將對應提交的標籤發布至 GHCR，確認分支最新提交後，再將 `latest` 指向已驗證的映像摘要。[伺服器映像](../../.github/workflows/publish-server-image.yml) · [Web 映像](../../.github/workflows/publish-web-image.yml) |
| 正式桌面版本 | 在審查完成的 `master` 提交加上 `fork-v*` 發行標籤，會重新驗證並建立草稿，內含 Windows x64 完整版、純用戶端、原始碼 ZIP 與校驗碼。維護者核對附件後將套件與驗證紀錄公布於[發行頁](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0)。Linux X11 桌面用戶端也可從原始碼執行。[發行流程](../../.github/workflows/release.yml) · [平台支援](desktop-portability.md) |

## 維護時從哪裡讀程式碼

| 想改動的責任 | 程式入口 |
|---|---|
| 快捷鍵、收音、視窗輸出 | [快捷鍵事件](../../core/client/shortcut/event_handler.py) · [麥克風流程](../../core/client/manager/mic_runner.py) · [文字輸出](../../core/client/output/text_output.py) |
| 通訊協定、工作狀態、結果派送 | [桌面訊息](../../core/protocol.py) · [工作狀態](../../core/server/state.py) · [結果派送器](../../core/server/connection/result_dispatcher.py) |
| HTTP 與瀏覽器、終端機介接 | [FastAPI 路由](../../fork_server/http_api/api.py) · [HTTP 結果路由](../../fork_server/http_api/task_router.py) · [瀏覽器 API](../../client/web/src/api/capswriter.ts) · [CLI](../../client/cli/capswriter_cli.py) · [TUI](../../client/tui/api.py) |
| 模型與 GPU 生命週期 | [引擎工廠](../../core/server/engines/factory.py) · [模型載入器](../../core/server/worker/model_loader.py) · [CrispASR 轉接器](../../core/server/engines/qwen_full_gguf.py) |
| 部署、回歸與上游同步 | [Compose](../../docker-compose.yml) · [驗證流程](../verification.md) · [Fork 整合細節](../architecture.md) · [上游同步指南](../upstream-sync-guide.md) |
