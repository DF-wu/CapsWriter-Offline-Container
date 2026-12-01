# 從 V2 升級到 V3

[文件首頁](README.md) · [English](../en/migration-v2-to-v3.md) · [V3 系統架構](architecture.md)

Windows 可將 V3 解壓到另一個資料夾試用；Docker 可先停止 V2，讓 V3 使用獨立的資料卷。兩條路徑都保留可啟動的 V2，直到 V3 通過一段真實語音的轉錄驗收。

| 目前的用法 | 從哪裡開始 |
|---|---|
| Windows 桌面 Client 連遠端 Server | 搬移連線、麥克風、快捷鍵、輸出設定、熱詞與 LLM 角色。[Windows 桌面版](#windows-桌面版) |
| Windows 完整版 | 依桌面步驟搬移設定，再為本機 Server 安裝選定模型與相符的 Windows 執行庫。 |
| Docker、Compose 或 Portainer | 備份使用中的設定及儲存空間，選定引擎，再切換服務。[Docker 與 Portainer](#docker-與-portainer) |
| 使用他人維運的 Web、CLI、TUI 或 SDK 服務 | 沿用維運者提供的位址與憑證，直接做[升級驗收](#升級驗收)。 |

**版本範圍。** V2.2 以 `fork-v2.2.0`（`90f9c66`）為準，這個版本已使用單一 Compose 檔。V2.0、V2.1 的 GPU、Web、模型綁定及設定管理則可能另用附加檔。下文的 V3 指令固定在 PR #30 的 `48aa159`。重現這次升級時，請使用該提交建置的 Windows 套件或容器映像；採用正式發行版時，請使用所選標籤對應的文件、套件與映像 digest。[V2.2 原始碼](https://github.com/DF-wu/CapsWriter-Offline-Container/tree/fork-v2.2.0) · [V2.0、V2.1 發行說明](release-notes.md) · [V3 PR 與 Windows CI 套件](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30)

需要立刻切回舊版？[Windows 回復步驟](#windows-回復到-v2) · [Docker 回復步驟](#docker-回復到-v2)

## 升級時會改變什麼

| 項目 | V3 行為 | 升級時要處理的事 |
|---|---|---|
| 語音辨識 | 預設官方 Qwen3-ASR，另一個支援的引擎是 Fun-ASR-Nano。 | 原本選 `qwen_asr` 或 `fun_asr_nano` 可沿用。若環境變數、Server JSON 或原生 Python 設定仍選 `sensevoice`、`paraformer`，須改成支援的值。V2.2 的 Docker 下載器已以 Qwen 和 Fun 為主。 |
| 模型卷 | Docker 只留一套**受管的 ASR 權重**。換模型時先移出舊權重，再下載新權重；官方 Qwen 的兩個 ONNX 及一個 GGUF 合計為一套。 | 為 V3 配置獨立模型卷。內容相符且驗證通過的權重可以沿用；切回已清除的模型時，需要重新取得權重。備份使用者自備的 GGUF。 |
| GPU 與啟動 | 實際加速方式取決於裝置映射、模型、映像及後端。`CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` 讓模型常駐記憶體。 | 搬移目前使用的裝置映射。若啟用閒置卸載，下一次辨識需等待重新載入。離線啟動需要已驗證的權重，且對應的執行庫必須可從本機取得。 |
| 用戶端 | 桌面聽寫走 WebSocket；Web、CLI、TUI、SDK 的檔案轉錄走選用的 HTTP API。 | 沿用主機、連接埠與認證方式，再用短錄音確認辨識及輸出。 |

## Windows 桌面版

1. 從托盤結束 V2 Client；若是完整版，也結束本機 Server。保留舊程式資料夾並作私人備份。包括散落在程式目錄的 `config_*.py`、熱詞及規則、`LLM/`、可能外移的 `user/`、本機模型、日誌，以及按年月日存放的聽寫日記和錄音。匯出的逐字稿可能在來源音檔旁。若曾設定 `CAPSWRITER_CLIENT_SETTINGS` 或 `CAPSWRITER_SETTINGS_PATH`，記下實際路徑並備份其 JSON。LLM 角色檔可能含有金鑰。
2. 將全新的 V3 套件解壓到**另一個資料夾**。已有遠端 Server 時選 `CapsWriter-Offline-Client-windows-x86_64.zip`；要在本機同時執行 Client 與 Server 時選 `CapsWriter-Offline-windows-x86_64.zip`。以下路徑指的是解壓後實際放置 EXE 的資料夾。
3. 開啟新的 PowerShell，改好最前面的兩個路徑。舊安裝已有 `user/` 時直接複製；若設定還在舊程式目錄，匯入工具會比對 V3 預設值並逐項列出結果。標示需要手動轉換的值請補到新設定中。試用期間，V3 另外使用一份日常設定 JSON。

```powershell
$old = 'D:\CapsWriter-V2'
$new = 'D:\CapsWriter-V3'
$oldDaily = if ($env:CAPSWRITER_CLIENT_SETTINGS) { $env:CAPSWRITER_CLIENT_SETTINGS } else {
    Join-Path $env:LOCALAPPDATA 'CapsWriter\client-settings.json'
}
$oldUser = if ($env:CAPSWRITER_USER_DIR) { $env:CAPSWRITER_USER_DIR } else { Join-Path $old 'user' }
Set-Location $new
$env:CAPSWRITER_USER_DIR = Join-Path $new 'user'
if (Test-Path $env:CAPSWRITER_USER_DIR) { throw 'Choose a freshly extracted V3 folder.' }
if (Test-Path $oldUser) {
    Copy-Item -LiteralPath $oldUser -Destination $env:CAPSWRITER_USER_DIR -Recurse -ErrorAction Stop
} else {
    .\start_client.exe --import-config $old
    if ($LASTEXITCODE -ne 0) { throw 'Review the import report before starting V3.' }
}
$env:CAPSWRITER_CLIENT_SETTINGS = Join-Path $new 'client-settings-v3.json'
if (Test-Path $oldDaily) { Copy-Item -LiteralPath $oldDaily -Destination $env:CAPSWRITER_CLIENT_SETTINGS -ErrorAction Stop }
.\start_client.exe --artifact-self-check
```

4. **完整版**在新的 `models/` 備妥選定模型，並安裝此版本指定的 Windows 執行庫 DLL。若原生 Server 有自訂設定檔，在本 PowerShell 將 `CAPSWRITER_SETTINGS_PATH` 指向私人副本，再核對該 JSON 及 `user/config_server.py` 中的模型設定。執行 `.\start_server.exe --artifact-self-check` 後，以 `Start-Process -FilePath (Join-Path $new 'start_server.exe') -WorkingDirectory $new` 在另一個程序啟動 Server，等待模型就緒。僅安裝 Client 的使用者可直接進行下一步。[Windows 模型與 DLL 安裝](desktop-portability.md)
5. 從同一個 PowerShell 啟動 `.\start_client.exe`，選擇原用的 Server 及麥克風。中英混說時，將辨識語言保留為 `auto`。先完成四秒試講，再對文字編輯器聽寫，檢查快捷鍵、文字是否進入正確視窗、熱詞、日記及錄音保留設定。[桌面試講](getting-started.md) · [日記與錄音](usage.md)

**正式切換。** 關閉 Client，先備份原本的日常設定檔，再將驗收過的 JSON 複製回平常使用的 `$oldDaily` 位置。新開的 PowerShell 會再次使用一般路徑。若有自訂 `CAPSWRITER_USER_DIR` 或 Server JSON 路徑，將啟動器改指向 V3 副本。需要登入時自動啟動的話，從 V3 設定視窗儲存該選項，再確認登錄的路徑指向新 EXE。這個 Windows 登入項目由同一個帳號的安裝共用。[設定優先序](user-config.md) · [開機啟動設定](../settings.md)

### Windows 回復到 V2

結束 V3 並關閉試用用的 PowerShell，從保留的 V2 資料夾啟動原本的 EXE。若仍在試用階段，V2 會從原位置讀取設定；若已正式切換，先還原備份的日常設定檔，以及曾變更的登入啟動路徑。V3 試用期間產生的日記、錄音可另存。

## Docker 與 Portainer

### 1. 備份使用中的 V2 部署

從 Docker 主機的舊 Compose 目錄開啟 Bash，保留同一個 shell 做切換與回復。將下面的 `v2` 陣列改成**平常啟動這份 V2 的指令**。若有專案名稱、profile、依序載入的 `-f` 檔或 `--env-file`，都加進去。例如 V2.1 的 NVIDIA 部署可能使用 `v2=(docker compose -p capswriter -f docker-compose.yml -f docker-compose.gpu.yml)`。先核對列出的服務，再進入停機步驟。

```bash
v2_dir=$PWD
v2=(docker compose)
v2_server=$("${v2[@]}" ps -q capswriter-server)
test -n "$v2_server" || { echo 'Select the running V2 project first.' >&2; exit 1; }
umask 077
backup=$(mktemp -d "$v2_dir/../capswriter-v2-backup.XXXXXX")
docker inspect --format '{{.Config.Image}} {{.Image}}' "$v2_server" > "$backup/server-image.txt"
docker inspect --format '{{range .Mounts}}{{println .Destination .Type .Source}}{{end}}' "$v2_server" > "$backup/mounts.txt"
"${v2[@]}" ps --services --status running > "$backup/running-services.txt"
cat "$backup/running-services.txt"
```

私下保存 V2 Compose 檔、`.env`、熱詞、掛載的金鑰檔、反向代理設定，以及 Server、Web 的實際映像 ID 或不可變 digest。驗收期間請保留 V2 容器與映像。記下自訂 bind 路徑、GPU 裝置、對外連接埠、CORS 來源與已啟用的 profile。磁碟需要容納原有資料、備份、V3 副本及解壓縮空間。若要縮短停機，可先建好 V3 映像。

維護時段內，等進行中的轉錄完成，再停止原本運行的服務。以下會從舊容器讀取實際掛載內容，涵蓋 named volume 及 bind mount。請限制備份的存取權限。若備份失敗，先重新啟動 V2 並確認問題，再繼續切換。

```bash
set -o pipefail
mapfile -t v2_running < "$backup/running-services.txt"
(
  set -e
  "${v2[@]}" stop "${v2_running[@]}"
  mkdir "$backup/models" "$backup/logs"
  docker cp "$v2_server:/app/models/." "$backup/models/"
  docker cp "$v2_server:/app/logs/." "$backup/logs/"
  docker cp "$v2_server:/app/hot-server.txt" "$backup/hot-server.txt"
)
```

舊 Server 有掛載 `/app/settings` 時，再執行下列步驟。若設定檔放在其他路徑，從實際位置備份。其他自訂掛載請依剛才記下的清單分別保存。

```bash
mkdir "$backup/settings"
docker cp "$v2_server:/app/settings/." "$backup/settings/"
```

### 2. 準備獨立的 V3 專案

選用未使用的專案名稱與新目錄。下例建置固定提交的預設 Server。若使用正式發行的 V3，請改用其固定版本原始碼與相符的映像。

```bash
v3_project=capswriter-v3-trial
cd ..
git clone --branch feat/v3-dictation-reliability https://github.com/DF-wu/CapsWriter-Offline-Container.git CapsWriter-V3
cd CapsWriter-V3
git checkout --detach 48aa159c70ab4e3fa9c47becedcaaa9dd2b3f666
cp .env.example .env
cp "$backup/hot-server.txt" hot-server.txt
docker build -f docker/server/Dockerfile -t capswriter-server:v3-48aa159 .
```

修改新 `.env` 中對應的欄位。以下選用官方 Qwen，模型卷名稱由 Compose 依專案加上前綴。`v3_project` 要和 V2 不同；如有自訂 bind 或 external volume，也要為 V3 配置獨立來源。V3 預設會另外建立設定卷、日誌卷及保存自備模型的 `capswriter-server-model-imports` 卷。

```dotenv
CAPSWRITER_SERVER_IMAGE=capswriter-server:v3-48aa159
CAPSWRITER_MODELS_SOURCE=capswriter-server-models
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=
CAPSWRITER_QWEN_GGUF_SHA256=
```

- **V2.0／2.1 的附加檔。** 把原本的設定搬到 V3 的單一 Compose 檔。依實際裝置啟用 NVIDIA 或 DRI 區塊，Web UI 改用 `web` profile，並套回原有的存取限制。V2.2 已是單一 Compose，直接比對新舊兩份即可。[Compose 與 Portainer 對照](../compose.md)
- **NVIDIA。** 官方 Qwen 與完整 Musci GGUF 使用不同執行庫。Musci 用 NVIDIA 推論時，建置對應的 CUDA 映像，開放 GPU 裝置，填入選定的 Musci 來源並設 `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`。Tesla P4 的 SM61 選項屬於分檔模型路徑。[Musci CUDA 設定](qwen-gguf-override.md) · [裝置設定](deployment.md)
- **既有用戶端。** 搬回監聽位址、對外發布位址及連接埠。HTTP 預設關閉；原本有啟用時，請同步恢復 API 金鑰或其檔案掛載、CORS 及 Web 使用的 API 位址，並確認從瀏覽器所在裝置可連上。設定管理必須使用金鑰，請妥善保存。試用 V3 Web 時，建置對應的 Web 映像並在 `.env` 指定它。[Web 建置與連線](getting-started.md)
- **Portainer。** 保留 V2 Stack 定義及其變數，以新的 Stack 名稱部署 V3。為 V3 配置獨立的資料卷及熱詞檔，以私密方式提供需要的憑證。V3 Stack 只載入新 Compose，移除舊的 additional Compose paths；共用原本的連接埠前先停止 V2 服務。此流程適用 Docker Standalone。[Portainer 操作細節](../compose.md)

先建立容器，保持停止狀態，將實際掛載來源與 V2 清單比對。`/app/models` 及 `/app/settings` 都必須使用 V3 專用儲存空間。若要全新下載，讓第一次啟動可連網即可；要沿用現有權重，請從備份複製到 V3 卷。

```bash
v3=(docker compose -f docker-compose.yml -p "$v3_project")
"${v3[@]}" config --quiet
"${v3[@]}" create capswriter-server
v3_server=$("${v3[@]}" ps -aq capswriter-server)
v3_image=$(docker inspect --format '{{.Image}}' "$v3_server")
docker inspect --format '{{range .Mounts}}{{println .Destination .Type .Source}}{{end}}' "$v3_server"
docker run --rm --network none --volumes-from "$v3_server" --entrypoint test "$v3_image" -r /app/hot-server.txt
```

最後一條指令會用映像內的使用者身分檢查熱詞檔。若失敗，請授權這個 UID 讀取 V3 綁定的熱詞檔後重試。若 API 金鑰使用檔案掛載，也請以該檔在容器內的路徑做相同檢查。

```bash
tar -C "$backup/models" -cf - . |
  docker run --rm -i --network none --volumes-from "$v3_server" --entrypoint tar "$v3_image" \
    --no-same-owner --no-overwrite-dir -xf - -C /app/models
```

若 V2 有保存設定，先將**設定檔本身**複製到另一個工作目錄。在該副本將已退役的 `values.model_type` 改成 `qwen_asr` 或 `fun_asr_nano`，保留最外層 `version` 和其餘欄位。即使關閉設定編輯，V3 仍會先驗證已保存的值，再套用環境變數。單一 Compose 中的日常設定若明確留空，就採用 JSON 的值；有填環境變數的欄位，則優先採用環境變數。

```bash
v3_seed=$(mktemp -d "$PWD/../capswriter-v3-settings.XXXXXX")
cp "$backup/settings/server-settings.json" "$v3_seed/server-settings.json"
```

修改完工作副本後，將它匯入新的設定卷。

```bash
tar -C "$v3_seed" -cf - server-settings.json |
  docker run --rm -i --network none --volumes-from "$v3_server" --entrypoint tar "$v3_image" \
    --no-same-owner --no-overwrite-dir -xf - -C /app/settings
```

### 3. 啟動 V3

```bash
"${v3[@]}" up -d capswriter-server
"${v3[@]}" ps
"${v3[@]}" logs --tail=80 capswriter-server
```

第一次啟動可能需要驗證模型、補齊執行庫或重新下載權重。若原本在模型卷內放了 `Qwen3-ASR/custom.gguf`，選用其他模型時，V3 會將它保存到自己的匯入卷。如果匯入卷已有同名且內容不同的檔案，先備份兩份，再處理衝突。換模型時若下載失敗，卷內可能暫時**沒有活動權重**。排除網路、寫入權限或雜湊錯誤後，用相同選項重試 `up -d`。[模型儲存與離線啟動](deployment.md) · [自備 GGUF 遷移](qwen-gguf-override.md)

## 升級驗收

| 情境 | 通過條件 |
|---|---|
| 桌面 WebSocket | Client 連到指定的 WebSocket 主機及連接埠（預設 `6016`）。按快捷鍵說「請打開我的 terminal」，放開後核對中文與英文都有辨識，文字進入正確的編輯器。 |
| 已啟用的 HTTP 用戶端 | HTTP 連接埠（預設 `6017`）上的 `/ready` 回傳 200。送出 `POST /v1/audio/transcriptions`，使用既有憑證、`model=whisper-1`，並省略 `language` 讓系統自動判斷；核對回傳文字中的兩種語言。 |
| Web、CLI 或 SDK 輸出 | 用慣用的檔案與格式轉錄，檢查文字或字幕時間碼。V3 Web 的 **TXT** 可匯出校正後的文字，**原始檔** 可匯出最初收到的回應。 |
| GPU 與持久化 | 在啟動紀錄確認引擎與後端，若部署要求 GPU，於轉錄期間查看實際使用量。重啟容器後重測。開啟閒置卸載時，再等超過設定時間，確認下一段音訊仍能完成辨識。 |

HTTP 可用專案的工具驗收。在 V3 專案目錄執行下列指令，換成實際可連線的位址、連接埠、私密金鑰檔，以及一段不含私人內容的中英試講檔。工具會檢查多種回應格式，並比對指定英文片段；最後請聽一次原始錄音，核對逐字稿的中英內容。

```bash
curl -fsS http://127.0.0.1:6017/ready
python check_http_api.py --host 127.0.0.1 --port 6017 --key-file /path/to/api-key \
  --audio mixed.wav --expect terminal
```

## Docker 回復到 V2

先停止 V3，釋出原有的連接埠與 GPU，再於原本的 Bash 中啟動保留的 V2 容器。服務、專案名稱、Compose 檔、映像及資料卷皆來自升級前的部署。切回後，使用同一個音檔驗收。若使用 Portainer，停止 V3 服務，再從原有的 V2 Stack 啟動保留的服務。

```bash
"${v3[@]}" --profile web stop
cd "$v2_dir"
"${v2[@]}" start "${v2_running[@]}"
"${v2[@]}" ps
```

若 V2 容器已被移除，使用備份的 V2 Compose 檔與原始映像 digest 重建，重新掛回 V2 原用的模型、設定、日誌、熱詞與金鑰。若原始資料也被變更，先在 V2 停止時從升級前備份還原，再啟動服務。需要留存的 V3 日誌與設定請分開保存；`down -v` 會刪除回復需要使用的資料卷。

## 演練紀錄

2026-12-01 在 Evergarden 的一次性容器，以 V3 工具匯入 V2.0、V2.1、V2.2 桌面版的散落設定，包含熱詞、角色及再次匯入；並以 V2.0、V2.1、V2.2 的設定載入器核對已保存的模型值。停止容器後備份，再用 UID 1000 還原到新資料卷，隱藏檔也成功保留。更改 V3 副本並重新啟動原有容器後，四個 V2 測試檔的 SHA-256 都與備份吻合。這次演練涵蓋資料與設定搬移；實體 Windows 麥克風、托盤與文字進入前景視窗的行為，請在目標電腦完成驗收。真實權重的冷、暖啟動另有[驗證紀錄](../verification.md)。

[詳細系統架構](architecture.md) · [疑難排解](troubleshooting.md) · [V3 驗收情境](v3-readiness.md)
