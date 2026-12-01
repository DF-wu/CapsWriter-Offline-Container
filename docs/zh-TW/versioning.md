# Fork 世代與發布管道

> [文件首頁](README.md) · 繁體中文 · [English](../en/versioning.md)

`master` 開發 fork v3。若要重建 v2 安裝，請使用對應的發行標籤。Fork 有自己的版本號，上游版本為 v2.6。

## 維護軌與權威 ref

| 維護軌 | 權威分支 | 上游血緣 | 變更政策 |
|---|---|---|---|
| fork v1 | `maintenance/v1` | PR #5 已同步上游至 `84912d5` 並遷移至 `core/` | 一次性完整上游同步已完成；保留 v1 server／容器／API 行為，恢復聚焦維護 |
| fork v3 | `master` 與 `fork-v3.*` 標籤 | 承接 fork v2.2 與上游 `84912d5` | 目前桌面端、後端與用戶端的開發主線 |
| fork v2 | `fork-v2.0.0`、`fork-v2.1.0`、`fork-v2.2.0` | 已包含上游 `84912d5`（PR #4） | 可使用歷代發行版重建或回復原安裝 |
| v1 稽核快照 | `archive/v1-legacy` 與 tag `fork-pre-reset-20260525-1411` | reset 前最後 v1 tree：`b46ca74` | 不可變的復原／稽核點，不直接在此開發 |

上游進行大型 `util/` → `core/` 重構前，v1 與 v2 的 Git 歷史便已分岔。
已完成的 v1 同步在獨立分支導入上游變更，並將 v1 整合移植到 `core/`；
沒有整批匯入 v2 產品。PR #5 合併後，`maintenance/v1` 也使用 `core/` 架構。
例行 backport 必須針對接收分支實際使用的架構移植，並通過該世代的檢查。

## v1 與 v2 歷史支援矩陣

| 能力 | fork v1 | fork v2 |
|---|---|---|
| 原有 Windows 桌面流程 | 保留舊版行為 | 保留上游行為 |
| Linux server 容器 | 維護支援 | 主要部署路徑 |
| Windows 原生 server | 舊版／人工打包 | 通用入口與打包閘門 |
| 可腳本化 CLI | 僅舊版腳本 | 支援 Windows 與 Linux |
| 互動式 TUI | 不回移 | 支援 Windows 與 Linux |
| 瀏覽器工作台 | 不回移 | 支援現代 Windows／Linux 瀏覽器 |
| OpenAI 形式轉錄 API | 同步時保留既有 v1 契約 | 測試 `whisper-1` 轉錄契約，不支援能力會明確報錯 |
| 新功能 | 納入已核准一次性同步的上游變更；其餘維持聚焦維護 | 是 |

「支援」表示文件指定的入口至少有對應自動化閘門。硬體、終端與真實模型的
發布證據會分開列示；絕不以一個 Linux 容器測試冒充 Windows 執行證據。

目前支援的引擎、用戶端及部署路徑見 [V3 系統架構](architecture.md)。

## v1 同步與 backport 規則

已核准的完整同步以 `84912d5` 為目標，可依整合需求遷移架構與依賴，但必須保留
v1 server／容器／API 行為、通過獨立 v1 檢查，並經自己的 PR 整合。此次作業
不代表已授權正式環境部署或版本發布。

除這次完整同步外，每一項 v1 變更都必須符合以下條件：

1. 修正重大／安全問題、恢復模型資產，或維持既有外部契約。
2. 針對當下 v1 架構實作（同步前為 `util/`，完成後為 `core/`），不整個複製
   v2 產品 module。
3. 加入聚焦的 regression test 或可重跑的隔離 smoke test。
4. 除非舊預設不安全，否則不得改變 v1 預設行為。
5. 只能使用 v1 專屬 Git tag 發布。若要發布 image，必須另建並審查 v1 專用
   workflow／tag；目前 `master` 並未設定這項 image 自動發布。

持續性的產品功能開發與 UI 重設計屬於 v3；未來若要再對 v1 進行大範圍上游
同步，必須另行明確決定範圍。

## 版本與 image 命名

- v1 release tag：`fork-v1.<minor>.<patch>`
- v2、v3 的發行標籤分別使用 `fork-v2.<minor>.<patch>`、`fork-v3.<minor>.<patch>`
- Release candidate 加 SemVer pre-release suffix `-rc.<n>`，並標記為 GitHub
  pre-release；final tag 不會重用 RC tag
- `master` 自動發布的 image tag：不可變的 `sha-<full-git-sha>`，以及只對
  當下 `master` tip 做 guarded promotion 的 `latest`
- 現行 workflow 不發布隨主要版本移動的 channel tag
- 此 tree 尚未自動發布 v1 image，且 v1 絕不可重用 `master` 映像的 `latest`

上游 tag 僅代表上游版本，本 fork 不會用相同名稱重建 release tag。

### 目前版本與發布邊界

`fork-v3.0.0` 的套件與伺服器版本均為 `3.0.0`。`/health`、`/ready` 會回傳 `fork_version: "3.0.0"` 及上游的 `version: "2.6"`。V2.2.0 的 `fork_version` 為 `2.2.0`。[V3 發行說明](release-notes.md) · [從 V2 升級與回復](migration-v2-to-v3.md)

合併到 `master` 就會啟動兩個 GHCR 映像的發布工作。需要部署指定版本時，請使用發行頁列出的固定映像。附件 `VALIDATION.md` 記錄標籤所指的提交、CI、打包流程、ZIP 校驗碼及映像 digest。外部 Portainer stack 需另行部署。[正式版下載](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.0) · [發布流程](releasing.md)

## 從 v1 移轉至 v2

請把移轉視為平行部署，不要做就地 Git merge：

1. 備份 `.env`、熱詞、角色檔與本機模型 cache。
2. 以不同 WebSocket／HTTP port 啟動 v2。
3. 執行 `/health`、`/ready`、模型列表，並以已知內容的中英文音訊轉錄。
4. 先把一個 CLI／TUI client 指向 v2，逐一驗證所需 response format。
5. 分批移動 client；在 rollback 期限結束前，讓 v1 保持停止但可復原。

設定名稱與能力差異會列在成對的 release notes。禁止用 v1 Python 原始碼覆蓋 v2。

## 同步上游

只有已合併到上游 `master` 的 commit 才會進入本 fork 的例行同步。大型未合併 PR
只能作為設計參考，不視為正式發布。目前主線保留 Python 3.10–3.12 與固定的
llama.cpp b7798 ABI 相容性，不會自動採用上游 Python 3.14 與 b10621 執行環境
假設。divergence guard 與 merge 流程請參閱
[上游同步指南](../upstream-sync-guide.md)。
