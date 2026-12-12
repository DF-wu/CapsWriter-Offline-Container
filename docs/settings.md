# 日常設定 / Daily settings

Windows Client 與 Server 分別保存設定：Client 管理此裝置的收音與輸出，Server
管理所有連線共用的辨識與資源上限。兩者都只在重新啟動對應程式後套用。
儲存不會自動中斷正在進行的錄音或重新啟動服務。

Client and server settings are separate. Saving changes takes effect after
restarting that component; saving never restarts the server automatically.
The existing Python configuration files remain available for advanced options.

## Windows 首次設定 / First Windows setup

使用已建置的程式執行 `start_client.exe --settings`，或依
[開發流程](development.md)安裝 desktop profile 後執行：

```powershell
python scripts/dev.py client --settings
```

1. 主機填 Server 的主機名稱或可連線 IP（同一台電腦填 `127.0.0.1`），連接埠預設 `6016`；主機欄不含 `ws://`
   或 HTTP 路徑。按連線測試確認 WebSocket handshake。
2. 選擇麥克風與快捷鍵，設定按住／切換錄音、繁體轉換、貼上與剪貼簿還原。
3. 儲存後開啟／重新啟動 Client，按快捷鍵說話，確認文字輸入目標視窗。
   執行中也可從 tray 的設定選單開啟視窗。

Enter a hostname/IP and WebSocket port, test the connection, select a microphone
and shortcut, then save and restart the client. A successful handshake confirms
connectivity; it does not prove the server model is ready or the microphone works.
Windows microphone, hotkey suppression and foreground typing require a real
Windows desktop acceptance check.

設定預設存於 `%LOCALAPPDATA%\CapsWriter\client-settings.json`；可用
`CAPSWRITER_CLIENT_SETTINGS` 指定其他路徑。只有明確覆寫的值會儲存，其他值
繼續沿用 `user/config_client.py` 與程式資料夾的 `config_client.py`（見
[升級不覆寫的設定](zh-TW/user-config.md)）。設定檔錯誤會顯示原因，不會靜默覆蓋。

Daily settings override `user/config_client.py`, which overrides the shipped
`config_client.py`; see [upgrade-safe settings](en/user-config.md).

麥克風保存名稱與音訊介面（例如 WASAPI），啟動時解析當前装置編號；同一介面
內仍有同名裝置時才加存編號。增減裝置後請重新選擇：PortAudio 無法識別
兩個名稱與介面完全相同、但互換編號的實體麥克風。舊版手填名稱仍可讀取。

多個 Client 設定視窗只合併各自修改的欄位，並以跨程序鎖串行儲存；同一欄位
以最後儲存為準。「恢復 Python 設定」會清除所有覆寫，舊視窗下次儲存不會
帶回未修改的舊值。同目錄的 `.lock` 檔為持續保留的鎖，無須手動刪除。

## 開機自動啟動與套用設定 / Start at login and applying changes

「啟動與系統」頁或托盤的「開機自動啟動」會在
`HKCU\Software\Microsoft\Windows\CurrentVersion\Run` 寫入 `CapsWriter Client`，
命令為 `start_client.exe --autostart`（原始碼版為目前 Python 加 `start_client.py --autostart`）。
不需系統管理員權限，也不寫入 `client-settings.json`；狀態以登錄檔為準，
可在「工作管理員 → 啟動應用程式」停用。視窗會分辨三種異常：被工作管理員停用、
程式資料夾搬移後路徑不符、非 Windows 平臺；重新勾選並儲存即更新路徑並清除停用標記。

`--autostart` 與一般啟動相同，只是在載入音訊與快捷鍵前先隱藏主控台；托盤停用
（`enable_tray = False`）或托盤無法建立時會保留／還原主控台，確保仍可操作與退出。
已有 Client 執行時，登入啟動會直接結束，不會多開。

從托盤開啟的設定視窗多一個「儲存並重新啟動 Client」：儲存成功後，設定視窗以結束代碼
通知原 Client，原 Client 走與托盤「重启」相同的流程重新啟動。直接執行
`start_client.exe --settings` 時沒有此按鈕，請儲存後從托盤選「重启」。
托盤同時只開啟一個設定視窗。

The Startup & system tab and the tray's *Start at login* item register
`start_client.exe --autostart` under the per-user `Run` key (no admin rights, not
stored in the JSON file). Task Manager can still disable it; the window reports a
disabled entry or a moved installation, and re-ticking + saving repairs both.
`--autostart` hides the console before loading audio/hooks, but restores it when
the tray is disabled or unavailable. A settings window opened from the tray offers
*Save and restart client*, which saves and then restarts the running client through
the tray's normal restart path.

## 組合快捷鍵與錄製 / Shortcut combinations and recording

在「錄音與快捷鍵」選取要修改的項目，可手動填入按鍵名稱，也可按「錄製按鍵」，
同時按住所需按鍵，再全部放開。錄製視窗顯示目前組合；Esc 或「取消」保留原值。
錄製前請先結束執行中的 Client，避免既有的全域快捷鍵同時觸發錄音。
錄製只處理此視窗收到的鍵盤事件，不會另外啟用全域監聽。
錄製完成後按「套用按鍵」（或「新增」），再儲存並重新啟動 Client。

In **Recording and shortcuts**, select an entry and type a key name or click
**Record keys** (`錄製按鍵`). Hold the desired keys together and release all of
them to fill the editor. Escape or Cancel preserves the previous value. Stop
the running client before recording, so its existing global shortcuts cannot
start audio capture. The recorder only handles events focused on its dialog.
Click Apply key or Add, then save and restart the client.

| 按鍵 / Keys | 手動輸入範例 / Manual input |
|---|---|
| 反引號與數字 / Backtick and digit | `` ` + 1 `` |
| 多個功能鍵 / Multiple function keys | `F1 + F2 + F3` |
| 延伸功能鍵 / Extended function keys | `F13`, `F14`（支援 / supports F1–F24） |
| 修飾鍵組合 / Modifier chord | `ctrl+shift+a` |
| 加號 / Literal plus | `plus`（避免與分隔符號混淆 / distinct from the separator） |
| 數字鍵盤 / Keypad | `numpad0`, `numpad_add`, `numpad_decimal` |
| 平臺專屬虛擬鍵碼 / Platform-specific virtual code | `vk_255`（十進位 / decimal 1–65535） |

大小寫、按鍵順序及分隔符號周圍的空白會統一；等價的組合不可重複設定。
錄製會保留修飾鍵左右側（例如 `ctrl_l+ctrl_r`）；手動輸入 `ctrl`、`alt`、
`shift`、`cmd` 可匹配任一側，使用 `_l`／`_r` 指定單側。
Esc 在錄製視窗用於取消，需要綁定時請手動輸入 `esc`。舊設定中的單獨 `+`
會自動正規化為 `plus`。
滑鼠仍使用單一 `x1`／`x2`，不與鍵盤混用。虛擬鍵碼依作業系統與鍵盤後端而異，
移到其他平臺時請重新確認；錄製器不會將 X11 硬體鍵碼當成虛擬鍵碼保存。

組合的所有按鍵同時按下時觸發一次；按住錄音模式在任一成員放開時結束，
切換模式則在下一次完整按下組合時停止。再次觸發前須先放開整組按鍵，
長按產生的重複事件不會重啟錄音。避免配置相互包含的快捷鍵，例如同時啟用
`f1` 與 `f1+f2`，因為按下第一個鍵時就可能啟動單鍵項目。

**組合鍵不阻擋原按鍵**，即使勾選「阻擋原按鍵」亦然；其他程式仍會收到組合。
單鍵在 Windows 保留既有阻擋與短按補發行為，X11 的既有限制亦不變。
建議選擇不會與其他程式或系統功能衝突的組合。

Case, order and separator spacing are normalized, and equivalent bindings are
rejected as duplicates. Recording preserves modifier sides (`ctrl_l+ctrl_r`);
type `ctrl`, `alt`, `shift` or `cmd` manually to match either side, or use `_l`/`_r`
for a specific side. Type `esc` manually to bind Escape, since it cancels the
recorder. Legacy standalone `+` settings normalize to `plus`.
Mouse bindings remain single `x1`/`x2` buttons. Virtual
codes depend on the OS/backend; recheck them after moving platforms. A chord
activates once when all members are held. Hold mode ends on the first member
release; toggle mode stops on the next complete activation. Release the whole
chord before activating it again. Avoid overlapping bindings such as `f1` and
`f1+f2`, since the single key can activate before the chord is complete.

**Multi-key chords pass through to other applications**, including when
Suppress is checked. Windows single-key suppression and short-tap replay remain
available; X11 retains its existing suppression limitations. Choose combinations
that do not conflict with desktop/application shortcuts. Real Windows keyboard
hooks and physical F13–F24 keys still require a desktop acceptance check.

## Server 圖形設定 / Server settings in the Web console

管理 API 預設關閉。全部設定已整合至唯一 `docker-compose.yml`，不需 overlay。
在 `.env` 設定 HTTP API、key、SETTINGS 開關及 Web origin：

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_KEY=replace-with-your-own-token
CAPSWRITER_SETTINGS_ENABLE=true
CAPSWRITER_HTTP_API_CORS_ORIGINS=http://127.0.0.1:8080,http://localhost:8080
```

```sh
docker compose --profile web config --quiet
docker compose --profile web up -d
```

Settings 使用 `capswriter-server-settings` volume 保存 `/app/settings`；HTTP port
預設只發布 loopback。GPU、模型與權限均在同檔設定，沒有 overlay 順序問題。
遠端瀏覽器的 API URL 必須可達，詳見[單一 Compose 指南](compose.md)。

Settings management remains opt-in and authenticated. Enable HTTP and settings,
set an API key, then use the `web` profile in the same file. This profile only
starts the UI; it does not enable API/authentication automatically. Enter the
server URL and token in the Web console, then open Server settings.

### 環境變數優先 / Environment precedence

優先序為 **非空環境變數 → 儲存的 JSON → 預設值**。從 `.env.example` 複製的
每日參數已有非空值，因此會顯示為環境變數控制、不能在 UI 編輯。要交由 UI
管理，先把 `.env` 中對應的值明確清空（KEY=），再重建容器；進階參數不受影響。

| UI 設定 | 對應環境變數 |
|---|---|
| 模型、硬體、Qwen 模式 | `CAPSWRITER_MODEL_TYPE`、`CAPSWRITER_INFERENCE_HARDWARE`、`CAPSWRITER_QWEN_PRESET` |
| Qwen／Fun-ASR CPU 執行緒 | `CAPSWRITER_NUM_THREADS` |
| 數字與中英空格 | `CAPSWRITER_FORMAT_NUM`、`CAPSWRITER_FORMAT_SPELL` |
| HTTP 檔案／時長／逾時 | `CAPSWRITER_HTTP_API_MAX_UPLOAD_MB`、`CAPSWRITER_HTTP_API_MAX_AUDIO_SECONDS`、`CAPSWRITER_HTTP_API_TASK_TIMEOUT` |
| HTTP 同時處理／等待數 | `CAPSWRITER_HTTP_API_MAX_CONCURRENT_REQUESTS`、`CAPSWRITER_HTTP_API_MAX_PENDING_REQUESTS` |
| WebSocket 連線／時長 | `CAPSWRITER_SERVER_MAX_WEBSOCKET_CONNECTIONS`、`CAPSWRITER_SERVER_MAX_WEBSOCKET_TASK_SECONDS` |

Nonempty environment values take precedence and lock their fields in the UI.
Clear the corresponding values in `.env` and recreate the container to let
saved settings control them. The single Compose file preserves empty daily
values. Removing a variable
instead restores its Compose default; explicitly set `KEY=` to unlock the field.

介面分別顯示執行中的有效值、下次啟動值及設定來源。儲存後顯示待重啟；
請選擇沒有辨識作業的時段重新啟動 Server。多個視窗同時修改會要求重新讀取，
避免舊頁面覆蓋較新的設定。Docker 會在重啟時先移出舊模型，再下載所選模型。原生部署需先備妥所選權重。`gpu` 仍沿用既有
「優先 GPU，失敗可回退 CPU」政策。

The UI distinguishes current and next-start values, reports validation errors,
and detects conflicting edits. Restart during an idle period after saving.
On restart, Docker removes the old managed weights before downloading the selected model. Native servers need the selected weights installed beforehand. GPU selection follows the existing fallback policy. API keys and advanced engine settings are not exposed
or edited through this endpoint.

### Source / Windows native server

明確匯出 `CAPSWRITER_SETTINGS_ENABLE=true`、`CAPSWRITER_SETTINGS_PATH` 與
HTTP API key，並啟用 HTTP API，再啟動 `start_server_universal.py`。
路徑必須可寫。原生模式不提供容器硬體／Qwen preset 選項，未覆寫的模型、
格式化與 CPU 執行緒沿用 `config_server.py`。明確設定的執行緒數也會套用到
Qwen 的生成與批次處理 context。

Native servers use the same authenticated API with an explicitly configured
writable settings file. Container-only hardware controls are omitted. Disable
`CAPSWRITER_SETTINGS_ENABLE` to disable remote management; saved settings still
apply while `CAPSWRITER_SETTINGS_PATH` is configured.

## 備份與還原 / Backup and recovery

保留 Client JSON、Server settings volume、原有 Python 設定與 `.env`。
Server JSON 格式為 `{"version": 1, "values": {}}`。v4 Client 使用
`{"version": 2, "overrides": {}}`，可從控制中心備份或還原預設。
Server 可備份後清空 `values` 並重啟以恢復預設。模型與錄音獨立保存。
[v3 升級至 v4](zh-TW/migration-v3-to-v4.md)

Back up the JSON files along with your advanced configuration and environment.
Use Control Center to back up or reset the v4 client profile. Models and recordings
are stored separately. [Migrate from v3 to v4](en/migration-v3-to-v4.md)
