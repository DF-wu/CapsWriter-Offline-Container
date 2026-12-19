# 從 v3 升級至 v4

[文件首頁](README.md) · [English](../en/migration-v3-to-v4.md) · [v4 開發紀錄](../V4.md) · [v3.0.1 發行頁](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.1)

本指南以 v3.0.1 為起點。Windows 先解壓到新目錄並使用設定副本。Server 先備份 Compose、掛載資料與目前映像，再部署經確認的 v4 套件或映像。已有 v2 部署的使用者可先完成上一版遷移。 [v2 升級至 v3](migration-v2-to-v3.md)

## 需要調整的項目

| 項目 | 升級時的動作 |
| --- | --- |
| Windows 設定 | v4 首次啟動將舊版 Python 覆寫、熱詞、規則、LLM 角色及 JSON v1 合併至 `client-settings.json` v2。既有 JSON v1 欄位優先。完成後到控制中心或 JSON v2 維護這些設定。 |
| 聽寫預覽和分段設定 | 要在錄音期間顯示文字，在控制中心「連線」勾選「即時聽寫預覽」，儲存並重啟 Client，再從系統匣打開「最近逐字稿」。自訂麥克風及檔案分段若被拒絕，先備份原檔，再將 `*_seg_duration` 和 `*_seg_overlap` 分別修正為 `60` 和 `4`，或在控制中心還原設定。分段至少 1 秒，重疊最多 8 秒且小於分段，兩者合計最多 64 秒。 |
| 備份與分享 | 控制中心的匯出可分別選擇是否包含麥克風與 LLM 金鑰。分享檔省略麥克風時沿用目標電腦的選擇。同名角色的服務商和設定端點相同時，省略的金鑰沿用本機值。要清空角色金鑰，在該角色明確設 `"api_key": ""`。端點或服務商變更時請重新配置金鑰。 |
| Web 工作臺 | 以 Server HTTP 根路徑為新預設入口，通常是 `http://localhost:6017/`。原本用獨立的 `8080` 或反向代理的部署可先保留該入口，驗收後切換連結與代理規則。瀏覽器歷史屬於原來的來源，切換前需下載要保留的逐字稿。遠端錄音使用 HTTPS。 |
| HTTP 用戶端 | SDK、CLI 與 TUI 可繼續指定 `whisper-1`。要用 Musci 或 Cohere 的原生長檔模式，先在 `/v1/models` 確認 `capswriter-crispasr`，再指定該名稱。`diarized_json` 要求左右聲道有不同內容，單聲道及同軌雙聲道回傳 HTTP 400。改用 JSON、TXT 或字幕可繼續轉錄這些音檔。 |
| Musci 權重 | `musci-q4_k` 指向 Q4_K imatrix 權重。從舊 Q4_K 升級需準備對應的新檔，或讓首次啟動下載。若使用別名並填過舊的 `CAPSWRITER_QWEN_GGUF_SHA256`，請清空以採用固定的新雜湊。自備 `local` 權重請備份實際檔案與其雜湊。 [Musci 模型與硬體](qwen-gguf-override.md) |

## 選用 Cohere Transcribe 2

標準版的 WebSocket 麥克風預覽可被定稿整段取代。自訂客戶端請用相同 `task_id` 的最新文字更新預覽，僅在 `is_final=true` 時送出一次完整文字。內建客戶端無須改設定。整句重辨上限 `CAPSWRITER_COHERE_FINAL_SECONDS` 預設 15 秒，可設 0 到 64 的整數。設 0 或超過上限時保留分段拼接。

**標準版預設改為 Q6_K。** 若要沿用測試版的 Q8_0，尤其是離線環境，請在首次重建前明確設定 `CAPSWRITER_COHERE_QUANTIZATION=q8_0`。留空或省略會改選 Q6_K。切換時先清除舊受管權重再下載，請先備份模型卷。切換失敗可還原備份，或連網改回原值再重建。只改秒數會沿用已驗證的權重。

使用 v4 Linux x86-64 映像及新版 Compose，依[四行設定](cohere-transcribe-2.md)選擇模型。預設 CPU，NVIDIA 主機裝妥 Container Toolkit 後，`CAPSWRITER_COHERE_BACKEND=cuda` 會自動要求 GPU。移除舊版手動 NVIDIA 區塊，取消強制 CPU 的設定。請使用小寫模型與後端名稱。建議使用 Docker Compose v2.39.4 或更新版本。先執行 `docker compose config --services`，若部署工具不支援 `extends` 或 `!reset`，請切換至相容的 Compose CLI。Musci 仍沿用手動 GPU 設定。

執行 `docker compose up -d capswriter-server`。語言改為 `auto` 或支援的代碼，清空 HTTP 提示詞並移除非零溫度。從已啟用的 HTTP API 的 `/ready` 核對模型，測試聽寫和 `whisper-1` 上傳。回退時還原原設定、映像與模型卷。

## 語言、提示詞與轉錄歷史

- `language` 最多 32 個字元，與 Server 的 WebSocket 限制相同。舊設定若超長，先備份，將 JSON 的 `overrides.language` 或舊設定的 `language` 改為 `auto` 或模型支援的語言代碼，再重新啟動或匯入。多行 `context` 無須手動修改：設定保留原文，傳送時換行及定位字元轉為空格，其他不允許的控制字元會移除。
- Web 歷史沿用原本的瀏覽器儲存格式，最多 20 筆。看到未儲存提示時，請在換檔或關閉分頁前下載原始結果及編輯後的 TXT。清除失敗時請確認瀏覽器的網站資料權限。下載不會重新寫入歷史。

## Windows Client

1. 從系統匣結束 Client。備份完整舊安裝，其中的 `user/`、程式目錄內的自訂 Python 設定、熱詞、規則及 `LLM/` 都可能參與遷移。另存錄音、日記與逐字稿。若設過 `CAPSWRITER_USER_DIR` 或 `CAPSWRITER_CLIENT_SETTINGS`，請備份它們實際指向的資料。完整備份請限自己可讀，其中可能含有 LLM 金鑰。
2. 將 v4 ZIP 解壓到新目錄。連遠端 Server 時用 Client-only 套件。同機執行 Server 時用完整版。以下 PowerShell 假設 `$old` 和 `$new` 指向實際放置 EXE 的目錄。

```powershell
$old = 'D:\CapsWriter-v3'
$new = 'D:\CapsWriter-v4'
$oldDaily = if ($env:CAPSWRITER_CLIENT_SETTINGS) {
    $env:CAPSWRITER_CLIENT_SETTINGS
} else {
    Join-Path $env:LOCALAPPDATA 'CapsWriter\client-settings.json'
}
$oldUser = if ($env:CAPSWRITER_USER_DIR) { $env:CAPSWRITER_USER_DIR } else { Join-Path $old 'user' }
$env:CAPSWRITER_USER_DIR = Join-Path $new 'user'
$env:CAPSWRITER_CLIENT_SETTINGS = Join-Path $new 'client-settings-v4.json'
if ((Test-Path $env:CAPSWRITER_USER_DIR) -or (Test-Path $env:CAPSWRITER_CLIENT_SETTINGS)) {
    throw 'Choose a freshly extracted v4 folder.'
}
if (Test-Path $oldUser) {
    Copy-Item -LiteralPath $oldUser -Destination $env:CAPSWRITER_USER_DIR -Recurse -ErrorAction Stop
}
if (Test-Path $oldDaily) {
    Copy-Item -LiteralPath $oldDaily -Destination $env:CAPSWRITER_CLIENT_SETTINGS -ErrorAction Stop
}
Set-Location -LiteralPath $new
.\start_client.exe --artifact-self-check
if ($LASTEXITCODE -ne 0) { throw 'Check the extracted v4 package.' }
.\start_client.exe --settings
```

3. 確認主機、連接埠、麥克風、快捷鍵、輸出、熱詞及 LLM 角色後儲存。檔案根物件應包含 `"version": 2` 與 `"overrides"`。若舊版曾直接修改程式目錄內的 `config_client.py`、`hot.txt`、`hot-rule.txt` 或 `LLM/`，可在試用路徑執行 `.\start_client.exe --import-config $old` 匯入舊目錄。這個指令會重建目標設定。若同時有舊的日常 JSON，隨後執行 `.\start_client.exe --import-config $oldDaily` 恢復其優先項目。有自訂 `CAPSWRITER_USER_DIR` 時，舊目錄匯入會讀取 `$old\user`，請用可信任的舊安裝副本，將相關覆寫放入該副本的 `user/`，或在控制中心補入這些值。
4. 完成四秒試講，再實際用全域快捷鍵聽寫至文字編輯器。確認音訊裝置、貼上、剪貼簿恢復、聽寫日記和錄音保留設定。若需要使用歷史錄音，可另行搬移舊檔。分享至另一台電腦時可選擇省略金鑰與麥克風，於目標電腦先試講再儲存。
5. 正式切換前，結束 v4 並另存 `$oldDaily` 原件。將試用成功的 v2 JSON 複製到日常啟動所用的設定位置，或讓啟動器繼續指向試用檔。若啟用了登入啟動，在 v4 控制中心重新儲存一次，使 Windows 啟動路徑指向 v4 EXE。

### Windows 完整版 Server

另備份 `user/config_server.py`、Server JSON、模型和 FFmpeg／原生執行庫。由新目錄啟動 Server，讓 `CAPSWRITER_SETTINGS_PATH` 指向 Server JSON 副本。需要同源 Web 工作臺時啟用 HTTP API，設定 API key 並啟用設定管理。待 Server 通過下文驗收後再切換日常 Client。 [Windows 模型與執行庫](desktop-portability.md) · [HTTP API 設定](openai-api.md)

### 回退 Windows

結束 v4 Client 和本機 Server，保留 v4 JSON 與新增錄音。將備份的 v1 JSON 還原到 v3 原先使用的位置。若原先沒有 JSON，將 v4 JSON 移到其他位置以恢復 v3 原先的讀取狀態。還原 Server JSON、`CAPSWRITER_USER_DIR` 與自訂設定路徑，再從保留的 v3 目錄啟動。登入啟動需在 v3 設定中重新儲存，使它指向 v3 EXE。

## Intel Mac 原生伺服器

保留原有的 V3 原始碼目錄與本機資料，以便回復。請在符合條件的 Intel Ventura 主機上，另開目錄建置 V4。透過 V4 啟動程式取得相同的 Musci 模型，再使用所選後端執行 WebSocket 驗證。若要沿用原連接埠，請先停止 V3 再啟動 V4。需要回復時，先停止 V4，再啟動保留的 V3 伺服器。[Intel Mac 原生建置與驗證](macos-intel-server.md)

## Docker、Compose 與 Portainer

1. 記下正在使用的 Compose 專案名稱、`.env`、映像 tag 或 digest、profile、反向代理規則、硬體和主機連接埠。用 `docker inspect` 的 `Mounts` 記錄實際模型、設定、日誌、熱詞及自備權重的位置。若在 Portainer，匯出 Stack YAML 及它的環境變數，並確認 Portainer 所用的專案名稱和 volume。
2. 等轉錄完成再停止 v3。備份 `.env`、Compose 檔與已掛載的憑證檔，以及 `/app/settings`、`/app/models`、`/app/logs`、`/app/hot-server.txt` 的實際內容。可用 `docker cp "$container:/app/settings/." "$backup/settings/"` 從仍保留的已停止容器複製資料。`$container` 是舊 Server 容器 ID，`$backup/settings` 須先建立。其他目錄同樣依實際掛載備份。保留舊映像和資料卷以便回退。
3. 使用 v4 的 Compose 檔和對應 v4 映像，保留同一專案名稱才會沿用原 named volumes。若要並行試用，改用不同專案名稱和連接埠，讓測試實例使用卷的副本。沿用原本的 GPU 映射與 `CAPSWRITER_QWEN_GGUF_SOURCE`，核對已驗證的權重與所選 CUDA／CPU 後端。準備正確版本的映像和權重後，以原專案的 `docker compose up -d capswriter-server` 或 Portainer 的 Stack 更新啟動 v4。
4. 啟用同源工作臺，在 `.env` 設 `CAPSWRITER_HTTP_API_ENABLE=true`、`CAPSWRITER_HTTP_API_KEY` 或相應 key file，再按需要開 `CAPSWRITER_SETTINGS_ENABLE=true`。若由設定頁管理某個欄位，確認 Compose 對應變數明確留空並重建容器。現有 Server 設定 JSON 及其 volume 可沿用。遠端代理須轉送到 Server HTTP 連接埠，且允許所需的上傳大小與等待時間。
5. 需要在長檔期間繼續聽寫時，設定 `CAPSWRITER_CRISPASR_ISOLATE_LONG_FILES=true` 並重建容器。這個選項預設關閉，第一筆原生長檔會啟動第二個 CrispASR 行程，因此需要額外的 RAM 或 VRAM。同時送入另一筆原生長檔會回 HTTP 429。若要並行處理 `whisper-1` 上傳，保留至少兩個 HTTP 併發名額。一小時雙聲道 WAV 約需 220 MiB 暫存空間，另外加上 multipart 上傳檔本身的大小。
6. 完成驗收後更新工作臺連結。若原來使用 `web` profile，可在銜接期間保留舊前端，等使用者下載需要的瀏覽器歷史再停止該服務。跨來源獨立部署須設定准許的 Web 來源。 [單一 Compose](../compose.md) · [設定與優先序](../settings.md)

### Server 驗收與回退

- 確認 `GET /health` 和 `GET /ready` 回應，然後用現有 API key 查詢 `GET /v1/models`。用一段真實錄音分別驗證 Windows WebSocket 聽寫與 `whisper-1` 上傳。完整 GGUF 模式再驗證 `capswriter-crispasr` 的字幕及左右聲道獨立的講者標記。若收到上傳或時長上限錯誤，檢查代理、CapsWriter 上傳上限、音訊時長上限及暫存磁碟。
- 開啟工作臺檢查總覽、日誌和測試。若啟用設定管理，儲存一項可還原的設定並重啟驗證，再恢復原值。確認代理的 HTTPS、工作臺網址，以及其他 Client 仍指向正確的 Server。
- 如需回退，先保存 v4 產生的設定和日誌，再停止 v4。還原 v3 的 Compose、`.env`、映像 digest、資料卷備份、Musci 權重及原本的代理配置。先啟動舊 Server 並驗證辨識，再恢復原本的 Web、CLI 與其他 Client。保留原始錄音和逐字稿。
