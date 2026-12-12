# 發布 fork 正式版

> [文件首頁](README.md) · 繁體中文 · [English](../en/releasing.md)

在已審閱的 `master` commit 上推送 `fork-vX.Y.Z` tag 即開始發布。
[`release.yml`](../../.github/workflows/release.yml) 會跑完發布 gate、從該 commit
建置 Windows 套件，並組好 **draft** GitHub Release；是否公開仍由人決定。

## Release matrix

| 附件 | 平台 | 適用對象 |
|---|---|---|
| `CapsWriter-Offline-Client-windows-x86_64.zip` | Windows 10/11 x64 | 只裝 Client，連到遠端或 container Server |
| `CapsWriter-Offline-windows-x86_64.zip` | Windows 10/11 x64 | Server 與 Client 同機使用（先裝好模型及執行庫即可離線辨識） |
| `CapsWriter-Offline-source.zip` | 不限 | tag commit 的 `git archive` |
| `SHA256SUMS` | 不限 | 三個 ZIP 的 checksum |
| `VALIDATION.md` | 不限 | 維護者核對的發行附件、映像、測試情境與驗證範圍 |
| Container image（不是 release 附件） | linux/amd64 | `ghcr.io/df-wu/capswriter-offline-server` 與 `-web`，每次推送 `master` 由 image workflow 發布；Linux Server 依 [Compose](../compose.md) 部署 |

刻意不提供 Windows 僅 Server 的 ZIP（完整版已涵蓋），也不提供 Linux tarball
（Linux 交付物就是 image）。

## Workflow 檢查內容

| Job | Runner | Gate |
|---|---|---|
| `resolve` | Ubuntu 24.04 | Tag 符合 `fork-vX.Y.Z[-suffix]`，且 commit 在 `master` 上 |
| `verify` | Ubuntu 24.04 | `scripts/verify_all.py --skip-web`（source、文件、上游差異、Server 與 scripts 測試）以及在隔離 hash-lock 環境執行的 HTTP API 功能性 contract |
| `desktop-tests` | Windows 2022 | 與 `portability.yml` 相同的桌面／打包 unit suites，加上免依賴 CLI 驗證 |
| `windows-package` | Windows 2022 | 以 [`windows-package.yml`](../../.github/workflows/windows-package.yml) 建置 `full` 與 `client`：hash-lock 建置、搬移、目錄與 reparse point 檢查、Client 版排除檢查、每個 EXE 的 `--artifact-self-check`，以及 `start_client.exe --status` smoke |
| `publish-draft` | Ubuntu 24.04 | 下載剛測過的 ZIP、加入 source ZIP、產生並重新驗證 `SHA256SUMS`、查詢 `sha-<commit>` image digest，建立或更新 draft |

只有 `publish-draft` 有 `contents: write`，且永遠不修改已公開的 release；若該 tag
的 release 已公開，job 會直接失敗。對既有 draft 重跑時，只替換附件，以及
`<!-- release-assets:start -->` 與 `<!-- release-assets:end -->` 之間自動產生的
區段；標記外你自己寫的內容會保留。每次寫入前都會重新確認仍是 draft。若要連
「refresh 執行中剛好被公開」的情況也排除，請開啟 **Settings → General → Releases →
Immutable releases**：公開後 GitHub 會拒絕任何附件變更。

## Intel Ventura 原始碼配置

宣稱支援原生 Musci 伺服器的版本，須以確切的候選原始碼執行 [Intel Ventura 實機發行驗證](macos-intel-server.md#實機發行驗證)。請將清除敏感資料的建置與驗證結果納入發行證據。標準驗證工作會執行可攜合約測試，原始碼封存檔包含建置配方與相依套件鎖定清單。

## 步驟

1. 合併 release PR，等 `master` 上的 `ci`、`portability` 與兩個 image workflow 通過。
2. 在 merge commit 上打 tag 並推送：

   ```bash
   git tag -a fork-v3.0.1 -m "fork-v3.0.1" <master-commit>
   git push origin fork-v3.0.1
   ```

3. 等 `release` workflow 完成。要重建既有 tag 的 draft（例如 runner 偶發失敗），
   手動執行 workflow 並填入 `tag`。
4. 開啟 draft release，在自動產生的標記之外補上重點與升級說明、附上
   `VALIDATION.md`，並核對 draft 內的 image digest。若 image 顯示「not published
   yet」，等該 workflow 完成後重跑第 3 步；你寫的內容會保留。
   升級說明可依賴 [`user/` 資料夾](user-config.md)：使用者把新版 ZIP 解壓覆蓋舊資料夾
   的前提是自訂內容已放在 `user/`。首次從沒有 `user/` 的舊版遷移時，請先解壓到
   另一個新資料夾，再於新資料夾執行 `start_client.exe --import-config <舊資料夾>`，
   從保持完整的舊資料夾匯入；匯入前不要覆蓋舊資料夾。
5. 公開 draft。

`maintenance/v1` 上的 tag 不會執行此 workflow：v1 的 tag tree 沒有 `release.yml`，
v1 維持只發 source 的路線。

## 本機預演

打包部分可在 Windows 依[打包指南](../../assets/BUILD_GUIDE.md)
重現；設定 `CAPSWRITER_BUILD_VARIANT=client` 即可建置僅 Client 包。
