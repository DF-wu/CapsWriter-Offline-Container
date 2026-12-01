# 開始使用

> [文件首頁](README.md) · [English](../en/getting-started.md) · [疑難排解](troubleshooting.md)

CapsWriter 的 Server 負責辨識，Client 負責錄音、送出音檔或顯示逐字稿。一台 Server 可以供多個 Client 共用。

| 你想先完成什麼？ | 從哪裡開始 |
|---|---|
| 在 Windows 的記事本、瀏覽器或聊天視窗聽寫 | [Windows 桌面試講](#路徑-awindows-desktop) |
| 在 Linux X11 桌面使用全域快捷鍵 | [Linux 桌面啟動](#路徑-blinux-x11-desktop) |
| 在 Linux 或 NAS 架設辨識服務 | [Docker 部署](#路徑-c-linux-container-server) |
| 已有 Server，想用瀏覽器或終端機轉錄 | [連接 client](#連接-client) |

本頁的四秒試講、最近逐字稿、校稿 TXT 匯出與 Musci CUDA 需要含有這些功能的 V3 版本。測試 PR 時，在其 **Checks → portability** 的成功執行紀錄下載 Windows 套件，或從 PR 分支建置映像。使用已發行版時，請依所選標籤的文件操作。[V3 PR](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30) · [正式發行版](https://github.com/DF-wu/CapsWriter-Offline-Container/releases)

## 路徑 A：Windows desktop

1. **準備 Server。** 若已有可連線的 Server，解壓 `CapsWriter-Offline-Client-windows-x86_64.zip` 即可。若要用這台 Windows 電腦辨識，請解壓完整版 `CapsWriter-Offline-windows-x86_64.zip`，依指南裝好 Qwen 模型及 llama.cpp DLL，再執行 `start_server.exe`，等模型載入完成。[模型下載與 PowerShell 安裝步驟](desktop-portability.md#準備下載的-windows-package)
2. **先試講。** 執行 `start_client.exe`。在 **連線** 填入 Server 主機及 WebSocket 連接埠（同機預設 `127.0.0.1`、`6016`），中英混說將 **辨識語言** 保持 `auto`。在 **錄音與快捷鍵** 選擇麥克風，再到 **試講與檢查 → 開始試講（4 秒）**，說「請打開我的 terminal」。看到 **試講結果** 出現逐字稿，就代表這支麥克風、目前填的位址與辨識服務已經連通。
3. **在應用程式中聽寫。** 按 **儲存並啟動**，點進記事本，按住設定頁顯示的聽寫鍵（預設 CapsLock），說完再放開。文字會送到該視窗。日後可從系統匣的 **設定** 回到試講頁。

| 遇到的情況 | 可以怎麼做 |
|---|---|
| 選了麥克風但沒看到音量 | 在 **試講與檢查** 按 **只測麥克風**。勾選 **只測麥克風時在本機回放** 可聽四秒樣本。USB 裝置重新插上後，到 **錄音與快捷鍵 → 重新整理麥克風** 重選。 |
| 有音量，但試講連不上 | 在 **連線** 核對主機及連接埠，按 **測試 Server 連線**。Docker 預設僅在主機本機發布服務，遠端桌面 Client 需先完成區網連線設定。[部署指南](deployment.md) |
| 放開按鍵後切換了視窗 | 從系統匣開啟 **最近逐字稿**，選擇該筆，核對原文和輸入狀態，編輯後按 **複製內容**。清單保留本次執行最近十筆聽寫。 |

熱詞、快捷鍵、錄音保存與檔案轉字幕的設定見[日常使用指南](usage.md)。舊版設定的升級步驟見[使用者設定](user-config.md)。

## 路徑 B：Linux X11 desktop

在已安裝 Client 與 Server 依賴的原始碼目錄，用登入 X11 的使用者開啟兩個終端機。本機辨識先在第一個終端機執行：

```bash
CAPSWRITER_SERVER_ADDR=127.0.0.1 python start_server_universal.py
```

在第二個執行 `python start_client.py`。若使用既有 Server，直接啟動 Client，填入該 Server 的位址。X11 支援鍵盤和常見滑鼠側鍵；快捷鍵也會傳給其他應用程式。使用 Wayland 或無桌面環境時，Web、CLI 或 TUI 可呼叫 HTTP API。[Linux X11 快捷鍵及依賴](desktop-portability.md#linux-x11-快捷鍵)

## 路徑 C： Linux container server

準備 Linux `amd64`、Git、Docker Engine 與 Compose，以及模型儲存空間。在新目錄取得 V3 測試分支，下列指令只在對應檔案尚未存在時建立設定：

```bash
git clone --branch feat/v3-dictation-reliability https://github.com/DF-wu/CapsWriter-Offline-Container.git
cd CapsWriter-Offline-Container
test -e .env || cp .env.example .env
test -e hot-server.txt || cp hot-server.example.txt hot-server.txt
```

**選定要部署的映像，再啟動服務。**

| 辨識方式 | 建置與設定 |
|---|---|
| V3 預設 Qwen | 在專案根目錄執行 `docker build -f docker/server/Dockerfile -t capswriter-server:v3-local .`，將 `.env` 的 `CAPSWRITER_SERVER_IMAGE` 設為 `capswriter-server:v3-local`。預設 Compose 可在 CPU 主機啟動。 |
| V3 Musci Q8_0，使用 NVIDIA GPU | 先依上列建立基底映像，再依指南建置 CUDA 版本、啟用 NVIDIA 裝置並指定 `cuda` 後端。可加 `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300`，閒置五分鐘後釋放模型；預設 `0` 常駐。[Musci CUDA 完整設定](qwen-gguf-override.md#在-nvidia-執行-musci) |
| 正式發行版 | 使用對應發行版本的 Compose 和 `.env.example`，沿用發布的映像。[版本選擇](versioning.md) |

若要使用瀏覽器或 CLI，先完成下一節的 HTTP 設定，再啟動服務：

```bash
docker compose up -d capswriter-server
docker compose ps
docker compose logs --tail=50 capswriter-server
```

首次啟動會下載模型。等待 `docker compose ps` 顯示 `healthy` 後，即可送出第一筆音訊。模型保存在 Docker volume。需要使用自備模型目錄、Intel／AMD DRI、Tesla P4 或對區網開放服務時，請依硬體與用途設定。[單一 Compose 指南](../compose.md) · [部署詳情](deployment.md#linux-container-profile)

## 連接 client

桌面 Client 使用 WebSocket `6016`。Web、CLI、TUI 與 SDK 使用 HTTP `6017`。若 Server 已由其他人部署，直接使用其提供的 API 位址和金鑰。自行部署時，在 Server 的 `.env` 編輯下列值，將範例金鑰換成自己產生的隨機字串。此例供同一台主機上的瀏覽器與 CLI 使用：

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_KEY=replace-with-a-long-random-token
CAPSWRITER_HTTP_API_CORS_ORIGINS=http://127.0.0.1:8080
CAPSWRITER_WEB_API_BASE=http://127.0.0.1:6017
```

執行 `docker compose up -d capswriter-server` 套用設定。啟動完成後，`curl -fsS http://127.0.0.1:6017/ready` 應回應成功。這表示服務能接受工作；啟用閒置卸載時，下一筆音訊會自動載入模型。

### 使用瀏覽器

測試 V3 Web 時，在 `.env` 設定 `CAPSWRITER_WEB_IMAGE=capswriter-web:v3-local`。從專案根目錄建置並啟動：

```bash
docker compose --profile web build capswriter-web
docker compose --profile web up -d capswriter-web
```

開啟 `http://127.0.0.1:8080`，輸入 API 金鑰，選擇一段短音檔並執行轉錄。看到逐字稿後可直接校稿，按 **TXT** 下載編輯後文字。原始 JSON 或保留時間碼的 SRT、VTT 可從 **原始檔** 下載。[Web 操作與瀏覽器錄音](web-console.md)

## 第一次成功轉錄

若使用 CLI，請在有 Python 3.10–3.12 的 Client 電腦、從專案根目錄執行。將短音檔放在該目錄並命名為 `sample.wav`。在 Bash 輸入 Server 設定的同一把金鑰，執行：

```bash
export CAPSWRITER_API_BASE=http://127.0.0.1:6017
read -rs -p 'API key: ' CAPSWRITER_HTTP_API_KEY
echo
export CAPSWRITER_HTTP_API_KEY
python client/cli/capswriter_cli.py transcribe sample.wav --format text
```

終端機會印出逐字稿。中英混說可省略 `--language`，讓模型自動偵測。其他選項包括批次輸出、使用金鑰檔與指定遠端端點。[CLI 用法](cli-client.md) · [TUI 鍵盤操作](tui.md) · [OpenAI SDK 範例](openai-api.md)

![TUI 工作台，上方為服務診斷，下方為音檔選擇與逐字稿](../assets/tui-workbench.svg)

## 下一步

- **日常使用與故障排除**：[設定與操作](usage.md) · [疑難排解](troubleshooting.md)
- **維運與升級**：[部署](deployment.md) · [支援與安全](support-security.md) · [版本說明](release-notes.md)
- **開發與驗收**：[V3 實測情境](v3-readiness.md) · [驗證 checkout](../verification.md) · [Windows 打包](desktop-portability.md#windows-打包與-http-api)
