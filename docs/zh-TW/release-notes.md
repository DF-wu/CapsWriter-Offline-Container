# Release notes 與 changelog

> [文件首頁](README.md) · [English](../en/release-notes.md) · [開始使用](getting-started.md)

## fork-v4.0.0 — 聽寫預覽、單檔設定與 Cohere Transcribe 2

**升級前請備份 Windows 安裝目錄、伺服器設定與模型卷。** 建議先解壓到新目錄試用。從 v3 升級請依[完整遷移與回退指南](migration-v3-to-v4.md)操作。[下載與校驗碼](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0) · [首次安裝](getting-started.md)

### Windows 與即時聽寫

- 連遠端或容器伺服器，下載 Client 版。要在 Windows 同機執行辨識，下載完整版並另裝模型與執行庫。Cohere Transcribe 2 在 Linux amd64 容器執行，Windows 使用 Client 連線。
- 控制中心集中管理連線、裝置、快捷鍵、熱詞、替換規則和 LLM 角色。首次遷移後改用 `client-settings.json` v2。分享時可省略本機麥克風和金鑰。舊版程式目錄內的自訂檔案請按遷移指南匯入。
- 在「連線」開啟「即時聽寫預覽」、儲存並重啟，從系統匣打開「最近逐字稿」。WebSocket 分段回傳預覽，放開按鍵後只送出一次定稿。自訂客戶端請依 `task_id` 更新同一筆文字。HTTP 檔案上傳仍在完成後回應。

### 伺服器與 Web 工作臺

啟用 `CAPSWRITER_HTTP_API_ENABLE=true` 並設定安全的 API 金鑰後，開啟 `http://127.0.0.1:6017/` 查看服務狀態、最近一小時的 HTTP 轉錄指標與事件，或直接試錄、上傳及匯出。重啟會清空記憶體內的統計。若要修改設定，另開 `CAPSWRITER_SETTINGS_ENABLE=true`。將要交由工作臺管理的環境變數留空。獨立的 8080 前端仍可選用，切換網址前請先下載瀏覽器歷史中的逐字稿。

一般 HTTP 用戶端可繼續使用 `whisper-1`。當 `/v1/models` 列出 `capswriter-crispasr`，可選用原生長檔、字幕與左右聲道講者標記。講者標記需要內容不同的左右聲道。另開長檔推論行程會額外佔用記憶體或顯存。[分離部署](../inference-service.md)須另設共用金鑰。

### Cohere Transcribe 2 標準版

整體預設模型仍是 Qwen3-ASR。Linux amd64 主機已安裝 NVIDIA 驅動、NVIDIA Container Toolkit 和新版 Docker Compose 時，在 v4 的 `.env` 填入下列四行即可。

```dotenv
CAPSWRITER_MODEL_TYPE=cohere-transcribe-2.0
CAPSWRITER_COHERE_QUANTIZATION=q6_k
CAPSWRITER_COHERE_BACKEND=cuda
CAPSWRITER_COHERE_FINAL_SECONDS=30
```

保留硬體設定 `auto`，執行 `docker compose up -d capswriter-server`。Compose 自動要求 GPU，容器下載並驗證標準版 Q6_K（約 1.80 GB）與 CrispASR v0.8.60。CUDA 失敗會停止啟動。若無 NVIDIA，將後端改成 `cpu`。範例的 30 秒是放開按鍵後整句重辨的上限，預設 15 秒。設 0 或超過上限會拼接分段，錄音不會截短。[完整設定與限制](cohere-transcribe-2.md) · [量化實測](../reports/experiments/cohere-quant-20261218/README.md)

**每個模型卷只保留一套受管權重，切換會先刪除舊檔。** 測試版 Q8_0 要離線沿用，首次重建前請固定 `CAPSWRITER_COHERE_QUANTIZATION=q8_0`。Musci 的 `musci-q4_k` 已更新為 imatrix 權重，請先備妥新檔或允許下載，並清除舊的自訂雜湊。若需回退，還原 v3 程式、JSON、Compose、映像及資料卷，再驗證聽寫。

## fork-v3.0.1 — NVIDIA 伺服器修正版

3.0.0 標準伺服器映像在 NVIDIA 上執行 Musci 時，會因缺少 CrispASR 使用的 CUDA 12 函式庫而在載入權重前退出。此版本將這些函式庫納入 Linux amd64 伺服器映像。使用 Musci Q8_0 時，請讓容器取得 GPU，並設定 `CAPSWRITER_MODEL_TYPE=qwen_asr`、`CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0` 與 `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`。拉取新映像後，沿用現有資料卷重建伺服器即可。[下載與映像 digest](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.1) · [Compose 與 Portainer 設定](qwen-gguf-override.md#在-nvidia-執行-musci) · [Issue #32](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/32)

## fork-v3.0.0 — 穩定版

V3 加入四秒試講、從 Windows 系統匣取回聽寫結果，以及官方或社群 Qwen3-ASR 權重選擇。**從 V2 升級前，請保留原程式資料夾和模型卷。** V3 的 Docker 伺服器會在準備選定模型時清除已替換的受管權重。[V2 → V3 升級與回復](migration-v2-to-v3.md) · [正式版下載](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.0)

### 該下載哪個檔案

| 辨識在哪裡執行 | 安裝方式 |
|---|---|
| 另一台主機 | 在 Windows 10／11 x64 桌面解壓 `CapsWriter-Offline-Client-windows-x86_64.zip`，填入伺服器的 WebSocket 位址與連接埠，預設為 `6016`。 |
| 這台 Windows 電腦 | `CapsWriter-Offline-windows-x86_64.zip` 內含用戶端與伺服器。啟動伺服器前，先準備選定模型與相符的 Windows 執行庫。[Windows 安裝步驟](desktop-portability.md#準備下載的-windows-package) |
| Linux 伺服器或 NAS | 使用本版標籤的 Compose 檔，以及發行頁列出的 `linux/amd64` 伺服器映像 digest。需要瀏覽器介面時，再啟用 Web 映像。[部署指南](deployment.md) |

發行頁另提供原始碼封存檔 `CapsWriter-Offline-source.zip`、三份 ZIP 的校驗碼 `SHA256SUMS` 和測試紀錄 `VALIDATION.md`。下載後，在 PowerShell 執行 `Get-FileHash .\CapsWriter-Offline-Client-windows-x86_64.zip -Algorithm SHA256`，將檔名換成你下載的 ZIP，再與 `SHA256SUMS` 中同名檔案的值比對。[第一次聽寫](getting-started.md) · [V3 系統架構](architecture.md)

### 從 fork-v2.2.0 升級後的變更

- **桌面聽寫。** 可先在本機測試麥克風、回放錄音，再向伺服器試講四秒。快速連按快捷鍵時，每段錄音獨立送出。若斷線或收音溢位，當次尚未完成的錄音會中止。Windows 使用者若在文字送出前切換視窗，可從系統匣的「最近逐字稿」取回、編輯與複製結果，本次執行最多保留十筆。[桌面驗收情境](v3-readiness.md)
- **設定與文字校正。** 可攜式的 `user/` 目錄保存 Python 設定覆寫、個人熱詞與 LLM 角色，升級時可沿用。從系統匣開啟的是目前使用的熱詞檔。音近熱詞校正與自訂替換規則可分別啟用。關閉 TXT 輸出後，檔案轉錄會保留音檔旁原有的同名 `.txt`。[個人設定](user-config.md) · [使用指南](usage.md)
- **瀏覽器與終端機。** Web Console 可將校稿後的文字下載為 UTF-8 TXT，原始字幕時間碼或 JSON 回應也可另行下載。TUI 按 **F2** 可開啟雙語伺服器設定頁，查看目前執行值、環境變數覆寫，以及下次重啟會生效的值。[Web Console](web-console.md) · [TUI](tui.md)
- **辨識與評測。** 伺服器減少長錄音累積時的重複複製，遇到空白結束標記或很短的尾段也能定稿，並把尾段計入音訊時長。評測工具可用同一批音檔比較不同引擎的中英混說辨識誤差、延遲、整段漏辨及無聲誤辨。[語音辨識評測](asr-benchmark.md)

### 模型與升級注意事項

1. **選擇支援的引擎。** 預設為官方 Qwen3-ASR。Docker 設定 `CAPSWRITER_MODEL_TYPE=qwen_asr`，並將 `CAPSWRITER_QWEN_GGUF_SOURCE` 和 `CAPSWRITER_QWEN_GGUF_SHA256` 留空。Fun-ASR-Nano 使用 `fun_asr_nano`。SenseVoice 和 Paraformer 已退役，請一併修改 V3 副本內已儲存的 `model_type` 與外部覆寫。中英混說可在桌面選自動偵測，HTTP 請求則省略語言提示。[升級驗收](migration-v2-to-v3.md)
2. **分開保存 V2 與 V3。** Windows 請解壓到新目錄，再從保留完整的 V2 安裝目錄匯入舊設定。Docker 請另建 V3 模型卷。卷內只保留一套使用中的受管 ASR 權重，已驗證相符的檔案可直接沿用。切換模型時，伺服器會在下載新權重前移除舊權重。停用自備的 `custom.gguf` 時，檔案會移至獨立的匯入卷。若切換途中斷網，恢復連線後以同一設定重啟即可重試。離線啟動需備妥選定的權重與執行庫。[模型卷與啟動流程](deployment.md)
3. **按需求釋放閒置顯存。** Musci 完整語音 GGUF 已固定版本，Q4_K 下載大小為 1.49 GB，Q8_0 為 2.51 GB。要在 NVIDIA 上執行，請從本版原始碼建置 Musci CUDA 映像、開放 GPU 裝置，並設定 `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`。預設值 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` 會讓模型常駐。設為大於零的秒數後，伺服器會在閒置達指定時間時釋放模型記憶體，等下一筆請求再載入。[Musci CUDA 與 GPU 設定](qwen-gguf-override.md)

**Evergarden 實測。** RTX 3080 上的 Musci Q8_0 在閒置卸載後釋放 3,796 MiB 顯存。以自動語言偵測辨識同一段 4.03 秒的中英混說錄音，請求完成時間中位數為模型常駐時 0.20 秒、卸載後首筆 1.45 秒。權重與執行庫已有快取時，新容器從啟動到 `/ready` 回應就緒用了 3.80 秒。首次下載的時間需另計。[GPU 逐次量測紀錄](../reports/evergarden-musci-q8-idle.json)

升級演練涵蓋三個 V2 正式版的設定匯入，Docker 切回 V2 後也逐檔核對了雜湊。Windows 實體麥克風、系統匣與前景視窗輸入可依指南在目標電腦驗收。[升級演練紀錄](migration-v2-to-v3.md) · [與 V2.2 的完整差異](https://github.com/DF-wu/CapsWriter-Offline-Container/compare/fork-v2.2.0...fork-v3.0.0)

## fork-v2.2.0 — 穩定版

已於 **2026-11-16** [正式發布](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v2.2.0)，tag 指向 `90f9c66`。

**Docker 升級注意：** 8 個 Compose overlay／範例檔已改為單一 `docker-compose.yml`
（PR #21）；以 `-f` 疊加的部署請依 [Compose 指南](../compose.md)遷移。

**Windows 桌面：** 新增可選的開機自動啟動（目前使用者的 `Run` 項目，可在設定視窗
「啟動與系統」頁或托盤切換）、只保留托盤圖示的 `--autostart` 背景啟動、從托盤開啟
設定時的「儲存並重新啟動 Client」、同時只開一個設定視窗，以及托盤／設定視窗開啟
日誌資料夾。詳見[日常設定](../settings.md)。

新增 `CAPSWRITER_TESLA_P4_OPTIMIZATION` 明確選用旗標，預設 `false`。
未設定或關閉時保留原 CPU／Vulkan 選擇；開啟才使用固定 b7798／CUDA 11.8／SM61
decoder，並驗證實際 CUDA 裝置為 Tesla P4。權重仍為原 FP16 ONNX encoder＋Q5_K_M
GGUF。CPU、低顯存 preset 與明確 CPU／Vulkan 選擇優先；已選定 CUDA 的啟動錯誤
會中止服務，不會偷偷退回 CPU decoder。

Fork metadata 為 `2.2.0`；上游維持 v2.6／`84912d5`、Python 3.10–3.12 及
llama.cpp b7798。編譯與測試均在免洗容器內，不安裝 host compiler、不調整時脈／
功耗。發布本身不會重新部署既有服務。實測範圍與限制見 [P4 指南](../tesla-p4.md)、
[發版檢查表](../releases/fork-v2.2.0.md)及[驗證紀錄](../releases/validation-fork-v2.2.0.md)。

## fork-v2.1.0 — 穩定版

已於 **2026-10-31** [正式發布](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v2.1.0)。
新增快捷鍵錄製、數字鍵盤／X11 自動重複修正、Client 實例鎖、托盤退出／重啟修正，
以及選用 NVIDIA 預加速、保存設定驗證、worker 活動／閒置管理及獨立權限 override。
Boost 仍預設關閉，與 GPU 推論及 2.2 的 P4 runtime 旗標分開；權限、支援與復原見
[NVIDIA boost](../nvidia-boost.md)。[原準備檢查表](../releases/fork-v2.1.0.md)為歷史紀錄，
其中待填欄位不代表本次 2.2 驗證結果。

## fork-v2.0.0 — 穩定版

發布日期：**2026-09-30**。這是 fork v2 的第一個穩定版，取代
`fork-v2.0.0-rc.1`。Tag 指向通過 CI、portability／Windows-package、server-image
與 Web-image workflow 的 `master` commit；GitHub Release 附上該 commit 的
Windows ZIP、`SHA256SUMS` 與 image 參照。

### 重點

- **上游同步至 `84912d5`**：包含 upstream v2.6（GPU 預加速、短句標點、延遲回車、
  托盤「日記」「重啟」、ITN 強化）與之後的跨分片 token 吞字修正、字幕兩遍式
  分行與句末時間。Fork 保留 Python 3.10–3.12 與固定的 llama.cpp b7798 ABI，
  不採用上游 Python 3.14／b10621 環境。
- **日常設定介面**：Windows Client 首次啟動／托盤「設定」視窗（連線、麥克風、
  快捷鍵、輸出）；Web Console 可選用、需驗證的 Server 設定頁。見
  [日常設定](../settings.md)。
- **統一開發指令**：`scripts/dev.py` 以隔離環境安裝、啟動、測試與建置；見
  [開發流程](../development.md)。
- **字幕修正**：無原生時間戳的引擎（例如 Qwen3-ASR）經 HTTP 輸出
  `srt`／`vtt`／`verbose_json` 時，segment 文字改以最終格式化文字為準，英文不再
  黏成一串、中文保留標點與數字轉換。
- **可靠性**：啟動取消與托盤關閉會等待完成、Server 可正常終止、Windows 重導向
  主控台的編碼錯誤不再中斷辨識、設定並行編輯不互相覆蓋。
- **文件**：重寫 README，新增[圖文使用教學](usage.md)與真實 Web／CLI／TUI 截圖。

### 需要注意的變更

- Fork 的依賴鎖定檔移到 `requirements/`（例如 `requirements-tui.lock` →
  `requirements/tui.lock`）。自行撰寫的安裝腳本請更新路徑；upstream 的
  `requirements-client.txt`、`requirements-server.txt` 仍在根目錄。
- 日期標記的驗證／審查紀錄移到 `docs/reports/`。
- 設定視窗與 Web Console 的提示文字不再預設特定主機名稱。

### 本版驗證證據

- GitHub Actions：CI、portability matrix（Ubuntu 24.04／Windows 2022 ×
  Python 3.10／3.12）、Windows package（hash-lock 建置、搬移、ZIP 往返、拒絕
  reparse point、兩個 EXE `--artifact-self-check`）、server／Web image 發布。
- 本機完整 `verify_all`：upstream divergence guard、文件、CLI 63、HTTP API 178、
  Docker bootstrap 64、scripts 398、Web 118 項測試。
- 真實模型：Linux x86-64、Qwen3-ASR 1.7B CPU（`cpu_only` preset）以 source
  runtime 執行；`/health`、`/ready` 皆為 ok，已知 5.6 秒中文音檔經 HTTP 轉出
  「開放時間：早上九點至下午五點。」，英文音檔的 `text`／`srt`／`vtt`／
  `verbose_json` 皆正確；Web Console、CLI、TUI 以同一 Server 實際操作並截圖。
  先前在 container 內的 WebSocket／HTTP 與設定生命週期驗證見
  [驗證紀錄](../reports/validation-20260919.md)。

### 未涵蓋於本版證據

下列項目沒有在本版執行實機驗收；在你的環境使用前請自行確認，並歡迎回報結果：

- Windows 實體麥克風、全域快捷鍵、托盤、前景視窗文字輸入與 Windows 上的模型推論。
- NVIDIA／Vulkan／DirectML GPU 推論與效能。
- Linux X11 桌面快捷鍵。
- 從 rc.1 或 fork v1 的升級／回滾演練。

## fork-v2.0.0-rc.1 — 跨平台 release candidate

Release candidate 日期：**2026-07-18**。`fork-v2.0.0-rc.1` 預定以 GitHub
pre-release 形式發布，不是 final `fork-v2.0.0` support claim。Exact tagged
`master` commit 必須通過 CI、portability／Windows-package、server-image、Web-image
workflows；較早的 branch／baseline run 不能替代。GitHub pre-release 會記錄這個
commit 的 run、artifact、checksum、image tag 與 digest。下方 real-device／model
qualification 仍須在 stable release 前補齊。

此 candidate 原先的維護政策將 v1 限於聚焦 backport。Fork V1 已列為 Legacy，停止安全更新與發版。

## Release 主題

此 snapshot 保留 upstream recognition engine，同時把過去偏 Linux-container 的
fork 文件與交付面，改成 evidence-based Windows + Linux product surface：

- Windows desktop／package entrypoint 持續支援，並加入選用 validated HTTP API。
- Linux desktop 加入有界 X11 hotkey，清楚拒絕 Wayland／headless，且不做不安全
  selective-suppression claim。
- Linux container/server 仍是主要 headless deployment。
- Web、standard-library CLI、hash-locked Textual TUI 提供本機 transcription
  service clients，但不取代 desktop app。

## Added

### Desktop portability

- Universal server entrypoint：HTTP API 關閉時保留 upstream desktop default；
  啟用時只套用 validated HTTP environment settings。
- Windows distribution 的 PyInstaller specification 已整合 universal server 與
  required server hidden imports。
- Platform-aware shortcut backend policy：native Windows、bounded X11 callback、
  actionable Wayland／headless unavailable。
- Pinned Ubuntu 24.04／Windows 2022、Python 3.10／3.12 portability matrix，驗證
  portable desktop／package contracts 與 no-GUI CLI。

### Server 與 API

- Linux Docker／Compose server：model bootstrap、GPU preference、CPU fallback、
  bounded backend probe、persistent model／hotword／log locations、readiness-aware
  health check。
- 選用 OpenAI 相容 `whisper-1` file transcription surface：health、readiness、
  models、五種 response format、explicit capability errors、bounded multipart／
  decode／admission／deadline、OpenAI-style error envelope。
- Dedicated exact-pin API contract environment：missing dependency、empty
  discovery、failure、skipped contract test 都會失敗。

### Clients

- React/Vite Web Console：recording／upload、readiness-aware preflight、cancellable
  transcription、五種 format、download、local browser TTS、runtime config、browser
  smoke、static Nginx image。
- Standard-library no-GUI CLI：health／readiness／models、single／batch transcription、
  atomic output、portable filename、local OS TTS、zipapp packaging。
- Bilingual Textual TUI：diagnostics、file transcription、optional bounded
  microphone、cancellation、atomic save、memory-only key。
- Fully resolved SHA-256 TUI dependency lock：由 Python 3.10、3.12 consume，並有
  strict no-skip Pilot／unit verifier。

### Release、security 與 documentation

- Root verification／cleanup orchestration、documentation link／accessibility
  checker、upstream-divergence guard、pinned workflow runner／action，以及有 gate、
  provenance／SBOM request 的 server／Web image publishing。
- Docker model download、ffmpeg helper、GUI recording／file transcription、worker
  shutdown、GPU boost、hotword Ollama、GGUF metadata read 都加入 safer default 與
  bounded subprocess／network cleanup。
- Paired English／繁體中文 getting-started、deployment、troubleshooting、support／
  security、versioning、portability、API、TUI、release docs；包含 accessible SVG
  diagrams 與真實 Textual capture。

## Changed behavior 與 compatibility notes

| 變更 | Operator／user 影響 |
|---|---|
| Root identity 改為 Windows + Linux | Windows user 留在本 fork 的 desktop/package docs；Linux 分成 X11 desktop 與 headless/client profiles |
| HTTP API 仍是 opt-in | Upgrade 不會自動取代既有 WebSocket／desktop behavior |
| 啟用的非 loopback API 需要 auth | 設定 key／key file；explicit insecure override 只限 isolated test network |
| API 驗證 unknown／unsupported field | 新 SDK field 不會在 local engine 忽略時看似成功 |
| `/v1/audio/translations` 明確 `501` | 使用 transcription；不宣稱 local translation |
| X11 強制關閉 shortcut suppression | 保留 listening，又不冒 whole-keyboard／pointer grab 風險 |
| Wayland／headless desktop hotkey 清楚 fail | 使用 X11 或 Web／CLI／TUI／file path |
| Web default key 發布需要兩個 setting | Configured key 不會意外寫入 public `/config.js` |
| TUI core install 使用 hash lock | 應重建 venv，不可混用任意 global／user packages |
| Log 預設省略 prompt／transcript | 只有明確 privacy／retention 決策後才啟用全文 log |

## Security fixes 與 hardening

- Authentication 與 declared body size 可在讀 upload 前拒絕；raw／file／decoded
  limits 與 bounded admission 限制 work。
- Cancellation／timeout 會透過 bounded cleanup 關閉 client stream、decoder
  process、pending API route、TUI-owned temp audio。
- Key-file 支援避免長期 command-line token；各 client contract 會 mask 或只在
  memory 持有 UI key。
- Container 預設 loopback publish、drop capabilities、啟用
  `no-new-privileges`，並從 build context 排除 local secret／model／archive。
- Client／server error 會限制 untrusted response／log preview，並 redact 反射的
  configured secret。
- Dependency lock、full-SHA action、read-only workflow permission、release gate、
  attestation 改善 supply-chain traceability。

完整 boundary 與 reporting path 請見[支援與安全](support-security.md)。

## 從早期 Linux-container-only fork presentation 移轉

1. 讓既有 deployment 停止但可復原。依 local policy 備份 `.env`、
   `hot-server.txt`、Compose override、key file、model／cache path、log。
2. 使用 fresh v2 checkout 或 immutable image，不可用舊 source tree 覆蓋。
3. Diff 目前 `.env.example`。HTTP API 仍預設關閉；明確啟用、設定 auth，並取消
   current Compose HTTP `ports:` mapping 的註解。
4. 確認 model／hardware selection。不應 request GPU 的 host 使用 explicit CPU
   settings。
5. 驗證 `/health`、`/ready`、`/v1/models`，以及每個所需 format 的小型 known
   transcription。
6. 一次移動一個 client：desktop、CLI、TUI、SDK，最後 Web；browser 設 exact
   CORS origins。
7. Rollback window 結束前保留 previous source／image／configuration。

需要 Windows desktop behavior 的 user 應留在本 fork 的
[桌面可攜性指南](desktop-portability.md)，不再被導向 repository 之外。

## 從 fork v1 移轉

Fork v1、v2 是架構與 Git history 都已分岔的 product generation。請用 parallel
deployment 移轉：

1. 備份 v1 configuration／model assets；
2. 在不同 ports 部署 v2；
3. 跑 readiness／model／known-audio checks；
4. 先把一個 client 指向 v2；
5. 逐步 migration，rollback window 內讓 v1 停止但可復原。

PR #5 已完成 V1 的最後一次上游同步。詳見
[維護政策](versioning.md)。

## 已知限制

- CI 不下載每一個 production model，也不證明 recognition quality。
- Windows CI 會 hash-install、build、搬移、ZIP round-trip、檢查並 import-smoke
  兩個 packaged EXE。該 exact ZIP 的 `models/` 是空的，也不含 GGUF runtime DLL 或
  FFmpeg；請依 desktop guide 的 checksummed prerequisite 流程準備。每個 shipped
  artifact 仍需真實 tray、shortcut、audio／FFmpeg、model／known-audio、hardware
  與 exit test。
- Linux global shortcut 需要 X11；Wayland／headless desktop hotkey 不支援。X11
  無法安全 selectively suppress 單一 key。
- GPU usability、memory、performance、fallback 依 target driver／device／model，
  需要 hardware evidence。
- Browser microphone 需要 loopback 或 HTTPS 與 user permission；browser TTS
  依賴本機 browser／OS voices。
- TUI microphone 依賴選用 platform-native `sounddevice`／PortAudio 與 real input
  device；file mode 仍可用。
- Local API 刻意只實作 bounded transcription subset，不含 streaming、
  diarization、translation 或所有現行 OpenAI Audio features。

## rc.1 當時列出的 stable 前 qualification

- Green portable Ubuntu／Windows matrix 與 isolated API／TUI jobs。
- Root verification、documentation、cleanup、Web browser／image smoke、
  supply-chain workflow source guards。
- 發布 binary 時實際 Windows package-job ZIP／digest 與 real desktop／hardware
  checks。
- 宣稱 Linux desktop shortcut 時的 real X11 check。
- Advertised model／CPU／GPU profiles 的 live readiness／known-audio results。
- Immutable image／source references、model／dependency provenance，以及適用的
  SBOM／attestation。
- Upgrade／rollback rehearsal 與 final known-limit review。

## Changelog sources

- 本頁記錄 fork v2 delivery／portability／API／client changelog。
- [`docs/CHANGELOG.md`](../CHANGELOG.md) 是本 fork 繼承的 upstream product／
  recognition history。
- [`docs/state-of-fork.md`](../state-of-fork.md) 是 reviewer 使用的 detailed
  implementation／verification inventory。
- Git tag 與 merge history 才是實際 released 內容的權威記錄；unreleased heading
  不是 release tag。

Fresh install 請讀[開始使用](getting-started.md)，upgrade 請讀
[deployment](deployment.md#upgrade-與-rollback)。
