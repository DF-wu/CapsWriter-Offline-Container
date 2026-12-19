# CapsWriter 使用文件

> 繁體中文 · [English](../en/README.md) · [專案 README](../../README.zh-TW.md)

首次使用請先完成一段聽寫，再依需要查設定。Server 負責辨識；Client 負責錄音、選檔和顯示結果。

## 依部署情境選擇

| 我想做什麼 | 從這裡開始 |
|---|---|
| 將既有 v3 部署升級至 v4 | [備份、升級、驗收與回退](migration-v3-to-v4.md) |
| 將既有 V2 部署升級至 V3 | [備份、升級、驗收與回復](migration-v2-to-v3.md) |
| 用 Windows 快捷鍵輸入第一句話 | [選安裝包、試麥克風、確認上屏](getting-started.md#路徑-awindows-desktop) |
| 在 Linux 或 NAS 架 V4 服務 | [部署正式映像並確認服務就緒](getting-started.md#路徑-c-linux-container-server) |
| 在 Intel Ventura 執行本機伺服器 | [在 CPU 或 Radeon 建置、驗證及執行 Musci](macos-intel-server.md) |
| 在 NVIDIA 上辨識中英混說 | [Musci Q8_0、自動語言偵測與閒置卸載](qwen-gguf-override.md#在-nvidia-執行-musci) |
| 使用 Cohere Transcribe 2 或 Nano | [設定 v4 本機 CPU 或 CUDA 推論](cohere-transcribe-2.md) |
| 在瀏覽器上傳音檔、校稿和下載 | [連接 Web Console，匯出 TXT 或原始字幕](web-console.md) |
| 在 Linux X11 桌面使用快捷鍵 | [設定桌面 Client](getting-started.md#路徑-blinux-x11-desktop) |

第一次成功後，[使用教學](usage.md)可查熱詞、檔案轉字幕、托盤與日記。[日常設定](../settings.md)說明如何更換麥克風和調整輸出。

## Server 文件

| 我需要…… | 請讀 |
|---|---|
| 追蹤音訊如何從用戶端進入辨識程序、再傳回逐字稿 | [V4 系統架構](architecture.md) |
| 啟動 Docker、Windows 原生或原始碼伺服器 | [部署](deployment.md) · [Intel Mac 伺服器](macos-intel-server.md) |
| 為 Web／CLI／TUI／SDK 啟用 HTTP `6017` | [OpenAI 相容 API](openai-api.md) |
| 理解 WebSocket `6016`、HTTP `6017` 與 readiness | [Server 與 Client 分工](server-and-clients.md#server-interface) |
| 設定 exposure、authentication、privacy 或 hardware claim | [支援與安全](support-security.md) |
| 排查 model、container、readiness 或 API 問題 | [疑難排解](troubleshooting.md) |

## Client 文件

| Client | Server 連線 | 指南 | Client 本機功能 |
|---|---|---|---|
| Windows／Linux X11 desktop | WebSocket `6016` | [桌面可攜性](desktop-portability.md) | Tray、hotkey、麥克風、檔案、文字注入 |
| Web Console | HTTP `6017` | [Web Console 指南](web-console.md) | Browser 錄音、history、download、browser／OS TTS |
| 無 GUI CLI | HTTP `6017` | [CLI 指南](cli-client.md) | File／batch automation、atomic output、選用 OS TTS |
| Textual TUI | HTTP `6017` | [TUI 指南](tui.md) | 鍵盤操作、檔案、選用 native 麥克風、儲存 |
| OpenAI SDK／curl | HTTP `6017/v1` | [API 指南](openai-api.md) | Integration 自己的 upload 與結果處理 |

上列 Client 都不含 ASR model。Web／CLI／TUI／SDK 需要選用 HTTP API；desktop
Client 使用 WebSocket，一般不需要 HTTP。

## 維運與 Release 文件

| 文件 | 適用對象與用途 |
|---|---|
| [V3 候選功能與測試情境](../reports/v3-feature-opportunities.md) | 後續開發順序，以及各項功能如何驗收 |
| [辨識品質評測](asr-benchmark.md) | 用同一批錄音比較混說錯誤、整句漏辨與無人聲誤辨 |
| [V3 設計與驗收](v3-readiness.md) | 查閱產品需求、設計取捨與驗收證據 |
| [Qwen3-ASR 社群 GGUF](qwen-gguf-override.md) | 以容器執行 Musci 或其他相容的完整語音辨識權重 |
| [Release notes](release-notes.md) | 檢視變更、migration、限制與 release evidence |
| [發布流程](releasing.md) | Maintainer 發布用：附件 matrix、CI gate、draft workflow |
| [升級不覆寫的設定](user-config.md) | Windows 使用者升級時保留設定、熱詞與 LLM 角色 |
| [疑難排解](troubleshooting.md) | 依 Server-first 診斷順序排查問題 |
| [驗證與清理](../verification.md) | Contributor 與 release operator |
| [版本與維護政策](versioning.md) | Maintainer 與規劃升級的使用者 |
| [Fork 整合與上游修改點](../architecture.md) | 修改 Server、sidecar 或 routing integration 的 contributor |
| [目前 fork 狀態](../state-of-fork.md) | 查核 implementation 與 evidence inventory 的 reviewer |
| [上游同步](../upstream-sync-guide.md) | 合併 upstream 正式變更的 maintainer |
| [上游產品 changelog](../CHANGELOG.md) | Recognition engine 與 upstream desktop 歷史 |

[開發環境與常用指令](../development.md)
