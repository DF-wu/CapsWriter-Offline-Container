# 支援與安全

> [文件首頁](README.md) · [English](../en/support-security.md) · [發行說明](release-notes.md)

本頁說明 CapsWriter V4 開發分支的支援範圍，以及預設的安全與隱私設定。支援矩陣分別列出自動測試涵蓋的行為，以及發行前須以實機或實際建置產物確認的項目。

![CapsWriter 驗證流程，涵蓋上游差異、桌面與 CLI、伺服器與 API、Docker、Web 與 TUI，以及產物清理](../assets/verification-pipeline.svg)

各項自動檢查涵蓋上游差異、Python 跨平台行為、使用雜湊鎖定相依套件的 Windows PyInstaller 建置、ZIP 解壓後的移動測試、EXE 匯入檢查、伺服器與 API、Docker、Web 建置與瀏覽器操作、使用鎖定套件的 TUI、文件及產物清理。發行前還須實際載入模型、轉錄已知內容的音訊，並在目標環境確認 GPU、顯示系統、瀏覽器裝置、系統匣與全域快捷鍵等適用功能。

## 支援詞彙

- **支援**。有明確的啟動方式與跨平台自動測試。發行前仍須完成表中列出的實機或產物驗證。
- **有限支援**。可用於預期用途，表中會說明重要的平台限制。
- **不支援**。此分支未實作或刻意停用，預期會顯示錯誤或改用替代方式。
- **沒有 release gate**。目前缺少固定的自動測試與實機驗證流程，尚未列入支援範圍。

## 平台與功能支援矩陣

| 平台或功能 | 狀態 | 自動測試 | 發行前須驗證的項目 |
|---|---|---|---|
| Windows desktop package | 支援 | Windows 2022／Python 3.12 hash-only dependency install、PyInstaller build、relocation／ZIP extraction、reparse-point inspection、兩個 EXE import smoke，以及四組 source matrix | 真實 Windows 的 tray、shortcut、microphone、FFmpeg、model/runtime asset、known audio、選用 API、CPU、DirectML 與 GPU profile，以及 clean child shutdown |
| Linux X11 desktop shortcut | 有限支援 | Backend detection、callback mapping、listener wiring、failure downgrade tests | 真實 X11 session、keyboard/mouse device、所選 shortcut 與 text-injection workflow |
| Linux Wayland global shortcut | 不支援 | Backend 回 unavailable，且不建構 listener | 使用 X11，或改用不需 global hotkey 的 Web／CLI／TUI／file workflow |
| Linux headless desktop shortcut | 不支援 | Headless backend 回 unavailable | 使用 container／source server 與非 desktop clients |
| Linux container server（`linux/amd64`） | 支援 | Dockerfile／Compose source guards、unit tests、health／readiness／image smoke gates | Selected model download/load、known audio、目標 CPU／GPU host、persistence、restart |
| Linux ARM64 container | 沒有 release gate | 沒有 ARM64 dependency lock、native runtime bundle、image build 或 model-load gate | 使用受支援的 `linux/amd64` host；不可從 portable Python-only check 推論支援 |
| CPU inference fallback | 支援 | Backend selection／fallback tests、configuration guards | 目標 CPU 上的 known-audio latency／quality |
| GPU acceleration | Selected backend／driver 可用時支援 | Probe／fallback 與 configuration tests | 實際 driver／device visibility、model load、memory、known audio、fallback observation |
| OpenAI 相容 transcription subset | 啟用時支援 | Dedicated exact-pin API contract no-skip job | Production release 的 live authenticated deployment 與 known audio |
| Web Console | 現代 Windows／Linux browser 支援 | Unit/type/build、browser mock smoke、static-image smoke | Target browser；使用 microphone 時的 permission／secure context；real API／model |
| 無 GUI CLI | Windows／Linux Python 3.10、3.12 支援 | 四組 OS／Python portability matrix 與 packaged zipapp smoke | 需要 `speak` 時的 target local TTS command／voice |
| Textual TUI core file workflow | Windows／Linux Python 3.10–3.12 支援 | Ubuntu 24.04／Windows 2022 × Python 3.10／3.12 四組 hash-locked no-skip Pilot matrix | Target terminal rendering；Windows release 需要 Windows terminal run |
| TUI 選用 microphone | Native stack／device 可用時支援 | Bounded recorder unit／Pilot contracts | Target OS 的 `sounddevice`、PortAudio、permission、real device、cleanup |
| [Intel Ventura 原生 Musci 伺服器](macos-intel-server.md) | 支援 Ventura 13.5 及其後的 13.x 版本 | 跨平台測試涵蓋主機條件、Radeon 選擇、模型版本固定與啟動流程 | 從新檢出的原始碼建置，以 CPU 和 Radeon 分別驗證兩套模型的 WebSocket 最終逐字稿，並保留 GPU 運算計時、排程與關閉紀錄 |
| macOS 桌面、Apple Silicon 與其他 Mac 配置 | 尚未納入發行驗證 | 個別可攜輔助程式測試 | 各項功能需另行驗證 |

支援範圍以上表列出的功能與配置為準。

## Security defaults

### Network exposure

- HTTP API 預設關閉。
- Compose 預設把 WebSocket、選用 HTTP、Web port 發布到 host loopback。
- 上游 source／desktop WebSocket 預設為 `0.0.0.0`；若 universal entrypoint
  只供本機使用，請設 `CAPSWRITER_SERVER_ADDR=127.0.0.1`。
- API bind 到非 loopback 時必須有 Bearer key／key file，除非明確設定
  `CAPSWRITER_HTTP_API_ALLOW_INSECURE_BIND=true`，且只用於 isolated trusted
  test network。
- CORS 使用 explicit allowlist；它不能取代 authentication。
- Client 會拒絕 URL credential、non-HTTP scheme、query、fragment；也不會帶
  credential 跟隨 redirect。

Remote access 應使用 maintained TLS reverse proxy 或 private overlay network，
保留 authentication，只發布必要 port，並維持 body／time／concurrency limits。

### Secrets

- 長期 server／CLI deployment 優先使用 `CAPSWRITER_HTTP_API_KEY_FILE` 或 secret
  mount／service-manager secret。
- TUI key 會遮罩且只存於記憶體；沒有 command-line key option。
- Web UI 內輸入的 key 只留 page memory。注入 `/config.js` 的 key 對所有可載入
  page 的人公開，因此 container 要求另設
  `CAPSWRITER_WEB_ALLOW_PUBLIC_API_KEY=true`。
- `.env`、key file、certificate、本機 archive 都排除於 Docker build context；
  不可 commit。
- Web 的 OpenAI-style、legacy `detail`、non-JSON、malformed-response 與 network
  error 會先轉成 control-safe 且有長度上限的文字，再遮蔽當次 request 使用的
  記憶體內 key，之後才寫入 React state 或畫面。Shared verification log 也會在
  可能反射 key 的位置 redact。

疑似 disclosure 後請 rotate key，並在 controlled restart 中更新 server／client。
不可把 active key 貼進 issue 或 transcript。

### Audio、transcript 與 log

- Asset 備妥後 inference 留在本機，但第一次 model／runtime bootstrap 可能連到
  configured download sources。
- HTTP prompt／transcript logging 預設關閉。啟用後會改變 privacy boundary，必須
  有 retention／access policy。
- TUI microphone WAV 使用 private temporary directory，會在 successful upload、
  cancel、replacement、normal exit 清除；failed upload 只為同 session retry 暫留。
- CLI／TUI output 寫到 user-selected path，並有 atomic replacement guard；TUI
  不會覆寫 source audio。
- Web settings 與最多 20 筆明文 transcript／raw history record 會放在 browser
  localStorage；這些 history 可能是敏感資料。手動輸入 API key 不會持久化。
  共用電腦應清除 site data；browser storage 不是 encrypted records system。
- Server log 預設位於 named volume；operator 負責 access、rotation、backup、delete。

沒有 explicit consent 與 redaction 時，不可把 private recording／transcript 當
public bug fixture。

### Resource 與 parser boundaries

API 會限制 raw／file upload size、decoded audio duration、active／pending requests、
response formats、multipart fields、ffmpeg output 與單一 end-to-end deadline。
Client 另有 timeout／response body limit。Unsupported field／capability 會被拒絕，
不會靜默忽略。

這些 control 可降低 accidental exhaustion 與 ambiguous behavior，但不會讓
unauthenticated public endpoint 變成安全 internet service。

### Container 與 supply chain

- Server container drop Linux capabilities 並啟用 `no-new-privileges`。
- Docker、TUI、Windows production-build Python dependency 使用 fully resolved
  SHA-256 hash lock。Server image lock 與 bundled llama runtime 針對
  `linux/amd64`；Windows lock 針對 CPython 3.12 x86-64 Windows，且只允許文件
  記載的 `srt` source exception；Web 使用 `package-lock.json` 與 `npm ci`。目前
  不宣稱 ARM64 server image 支援。
- CI runner 與 third-party action 有 pin；checkout 不保留 write credential。
- Server／Web publish workflow 先跑 gate，並要求 provenance／SBOM attestation。
  Server workflow 在 promotion `latest` 前，會 pull 並 smoke-test exact pushed
  digest 的 dependency consistency、runtime import、non-root execution 與
  entrypoint syntax。Consumer 仍應 pin immutable image digest，並驗證
  registry／attestation。
- Model asset 是 runtime data，不是 source-code unit test 能證明的項目。Controlled
  deployment 應記錄 source／version／checksum。

## Vulnerability reporting

若 fork repository 有 private vulnerability-reporting channel，請優先使用。內容
應包含 affected source commit／image digest、surface、minimal reproduction、
impact、proposed disclosure timeline；不可包含 live key、private audio 或 unrelated
environment dump。

若尚未啟用 private channel，請透過 repository maintainer／contact surface 聯絡
fork maintainer 並要求 private channel。Public issue 可以只說有 security report，
在 fix／disclosure plan 確認前不可放 exploit details。

若 vulnerability 來自 upstream engine／product，而非 fork 新增內容，也應與
upstream project 協調。Fork-specific API、container、portability、Web、CLI、TUI、
release-pipeline 問題則屬於本 fork。

## 一般 support request

提出前：

1. 依[疑難排解診斷順序](troubleshooting.md#診斷順序)操作。
2. 能做到時，請在 clean supported path 重現。
3. 附上 source commit／image digest、platform／session、Python／client、model／
   hardware selection、sanitized readiness response、bounded logs。
4. 說明 small known file 是否成功。
5. 移除 key、recording、transcript、prompt、personal path；只有 essential minimal
   redacted sample 可例外。

Hardware／model-quality report 需要 target hardware／model／audio evidence；只有 CI
output 不足。

## Release evidence

做 supported release claim 前應保留：

- portable Ubuntu／Windows matrix logs；
- isolated API contract 與四組 Ubuntu／Windows TUI no-skip logs；
- root verification、Web build／browser／image smoke、docs、cleanup logs；
- 宣稱支援 Mac 原生伺服器時，保留 [Intel Ventura 實機驗證](macos-intel-server.md#實機發行驗證)；
- 發布 Windows binary 時實際上傳 ZIP、digest，以及 hash-install／build／
  relocation／兩個 EXE self-check workflow results；
- 宣稱 Linux desktop shortcut 時的 real X11 results；
- 每個 advertised CPU／GPU／model profile 的 live readiness 與 known-audio
  transcription；
- immutable source／image reference 與 dependency／model provenance；
- rollback instruction 與 known limitations。

Command 請見[驗證](../verification.md)，目前 snapshot 請見
[release notes](release-notes.md)。

## Lifecycle

Fork V1 已列為 Legacy，停止安全更新與發版。

V3 為目前的發行分支。V4 的開發與升級方式請參閱相關文件。[V4 升級指南](migration-v3-to-v4.md) · [版本與維護政策](versioning.md)
