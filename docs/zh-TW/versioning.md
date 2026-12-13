# Fork 世代與發布管道

> [文件首頁](README.md) · 繁體中文 · [English](../en/versioning.md)

目前以 V4 為開發主線。升級與回復方式請見 [V3 至 V4 移轉指南](migration-v3-to-v4.md)。最新正式版為 `fork-v3.0.1`。本 fork 的版本號與上游 v2.6 各自獨立。

## 維護軌與權威 ref

| 世代 | 版本來源 | 政策 |
|---|---|---|
| V4 | `v4` | 桌面端、伺服器與用戶端的變更先在此整合，再合併至 `master`。 |
| V3 | `fork-v3.*` | 使用發行標籤重建已發布的版本。 |
| V2 | `fork-v2.*` | 歷史版本，供重建與回復使用。 |
| V1（Legacy，已停止支援） | `maintenance/v1` | 僅保留歷史原始碼。停止錯誤修正、安全更新、修補回移、上游同步與發版。 |

PR #5 已完成 V1 最後一次上游同步至 `84912d5`，並將整合程式遷移至 `core/`。先前的快照 `archive/v1-legacy` 與標籤 `fork-pre-reset-20260525-1411` 固定在 `b46ca74`。停止支援的範圍僅限 fork V1，HTTP `/v1` API 繼續支援。

## 版本與 image 命名

- v2、v3 的發行標籤分別使用 `fork-v2.<minor>.<patch>`、`fork-v3.<minor>.<patch>`
- Release candidate 加 SemVer pre-release suffix `-rc.<n>`，並標記為 GitHub
  pre-release；final tag 不會重用 RC tag
- `master` 自動發布的 image tag：不可變的 `sha-<full-git-sha>`，以及只對
  當下 `master` tip 做 guarded promotion 的 `latest`
- 現行 workflow 不發布隨主要版本移動的 channel tag

上游 tag 僅代表上游版本，本 fork 不會用相同名稱重建 release tag。

### 目前版本與發布邊界

`fork-v3.0.1` 的套件與伺服器版本均為 `3.0.1`。`/health`、`/ready` 會回傳 `fork_version: "3.0.1"` 及上游的 `version: "2.6"`。V2.2.0 的 `fork_version` 為 `2.2.0`。[V3 發行說明](release-notes.md) · [從 V2 升級與回復](migration-v2-to-v3.md)

合併到 `master` 就會啟動兩個 GHCR 映像的發布工作。需要部署指定版本時，請使用發行頁列出的固定映像。附件 `VALIDATION.md` 記錄標籤所指的提交、CI、打包流程、ZIP 校驗碼及映像 digest。外部 Portainer stack 需另行部署。[正式版下載](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.1) · [發布流程](releasing.md)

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
