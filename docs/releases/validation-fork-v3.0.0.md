# CapsWriter Offline V3.0.0 驗證紀錄

發行標籤為 `fork-v3.0.0`。此頁記錄發版分支的容器測試，以及 PR #30 的功能驗收與實機量測。GitHub Release 提供三個 ZIP、`SHA256SUMS` 與記載正式發行提交和成品查驗結果的 `VALIDATION.md`。[正式發行頁](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.0)

## 發版分支驗證

在 Evergarden 的一次性 Python 3.11 容器中，以 Docker `--init` 啟動並執行 `python scripts/verify_all.py --skip-web`。CLI 63 項、Docker 後端 115 項全部通過。HTTP API 的 193 項中有 46 項略過，專案腳本的 639 項中有 89 項略過，兩套均無失敗。完整依賴的 HTTP API 與 Windows 打包由 GitHub Actions 另行驗證。文件檢查涵蓋 102 份 Markdown。套件與服務版本皆為 `3.0.0`，上游版本為 `2.6`。

前一輪伺服器映像發布在下載 Ubuntu 套件索引時逾時。改用 Ubuntu Azure 鏡站後，Evergarden 的 Ubuntu 22.04 容器驗證了四個已簽章索引、兩個映像建置階段的套件解析與 `tini` 安裝。[前一輪工作紀錄](https://github.com/DF-wu/CapsWriter-Offline-Container/actions/runs/46670193548)

## 合併前的自動驗證

PR #30 在 `7467f2cf61dc6f094c9a62f8a77b792a8e838a89` 通過 CI 與 portability 工作流程，隨後合併為 `3072cbd6dbf7c5baa1a3654b58a34ec1b1d27847`。[合併紀錄](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30)

| 測試範圍 | 通過項目 |
|---|---|
| 核心與 API | 專案整合檢查、HTTP API 契約、服務生命週期，以及 Ubuntu 24.04／Windows 2022 × Python 3.10／3.12 的 TUI 測試。[CI](https://github.com/DF-wu/CapsWriter-Offline-Container/actions/runs/46628964332) |
| 可攜性與 Windows 套件 | 同一個作業系統／Python 組合的四組相容性測試，及 Windows 2022、Python 3.12 的僅用戶端與完整套件兩項打包工作。[Portability](https://github.com/DF-wu/CapsWriter-Offline-Container/actions/runs/46628964412) |

## Evergarden 容器驗收

2026-12-01 使用一次性容器和獨立模型卷，透過 Docker 伺服器實際使用的下載程式測試模型切換。該輪 115 項 Docker 後端回歸全部通過。[測試情境](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/48aa159/docs/zh-TW/v3-readiness.md) · [執行紀錄](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30)

| 情境 | 觀察結果 |
|---|---|
| 升級舊模型卷並離線重啟官方 Qwen | 移除 1,951,570,656 bytes 的舊 ZIP。三個已安裝權重的 inode 與修改時間均相同，斷網仍可沿用。 |
| 官方 Qwen → Musci Q4_K → 官方 Qwen | 斷網切換先移除舊權重，卷中暫時沒有作用中的權重。恢復連線後重試，成功安裝 1,490,915,200 bytes 的 Q4_K，再以新容器離線驗證。切回官方 Qwen 後，三個權重也通過離線驗證。 |
| 官方 Qwen ↔ Fun-ASR-Nano | 實際切換兩套權重。新的離線容器可用既有封存檔還原 Fun 執行庫並驗證已安裝的 Fun 權重。 |
| 自備 GGUF 跨卷保存 | 以 60 bytes 測試檔實測移至獨立匯入卷與還原，驗證範圍為檔案保存。 |
| V2 升級與回復 | V2.0、V2.1、V2.2 的桌面設定經原始碼匯入入口處理，涵蓋熱詞、角色與重複匯入。Docker 備份以 UID 1000 還原至新卷，保留隱藏檔。修改 V3 測試資料並切回 V2 後，四個 V2 測試檔的 SHA-256 均與備份相符。 |

模型檔案與離線條件可在下載程式的驗收紀錄逐項查閱。升級指南附有 Docker 還原步驟，並列出須在使用者 Windows 電腦驗收的實體麥克風、托盤與前景文字輸入。[模型驗收紀錄](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/7467f2c/docs/verification.md) · [V2 → V3 遷移演練](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/7467f2c/docs/zh-TW/migration-v2-to-v3.md)

## RTX 3080 的閒置卸載與冷啟動

Evergarden 配備 10 GiB RTX 3080。測試容器使用 CrispASR 0.8.55、CUDA 與 Musci Q8_0，以同一段 4.03 秒的 ASCEND 中英混說錄音執行 HTTP 請求。請求省略語言參數，交由模型自動偵測。[逐次量測與測試映像識別碼](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/7467f2c/docs/reports/evergarden-musci-q8-idle.json)

| 情境 | 實測結果 |
|---|---|
| 模型常駐或卸載後收到下一筆音訊 | 常駐請求中位數為 0.20 秒。三次卸載後首筆請求分別為 1.44、1.45、1.55 秒，包含上傳至取得完整逐字稿的時間。 |
| 三秒閒置後釋放顯存 | CrispASR 釋放 3,796 MiB，休眠時 `/ready` 仍回應 HTTP 200。兩筆同時喚醒的請求共用一個 CUDA 程序，分別於 1.41 秒與 1.55 秒完成。 |
| 重新啟動容器直到 `/ready` | 已快取模型和原生執行庫時約 3.80 秒。僅快取執行庫、需下載 Q8_0 權重的單次量測為 60.17 秒，受當時下載速度影響。 |

這組數據描述候選版本在一段錄音上的啟動與請求延遲。若要比較 Q4_K 和 Q8_0 的辨識品質，可用相同的中英混說錄音與參考稿測量混合錯誤率（MER）。[重跑卸載與喚醒測試](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/7467f2c/docs/zh-TW/qwen-gguf-override.md) · [ASR 評測方法](https://github.com/DF-wu/CapsWriter-Offline-Container/blob/7467f2c/docs/zh-TW/asr-benchmark.md)
