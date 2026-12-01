# CapsWriter V3 設計與驗收

繁體中文 · [English](../en/v3-readiness.md) · [V3 功能討論 #29](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/29)

V3 從日常聽寫開始。按住 CapsLock 或自訂快捷鍵，說完後放開。Client 應將一份逐字稿送到原本要輸入的視窗，或保留結果供使用者手動複製。錄音、檔案或網路停滯時，Server 仍須限制保留的音訊與待處理工作量。各輪實作的取捨與證據記在 V3 討論 issue。

## 需求與設計

| 需求 | 設計 |
|---|---|
| 快速切換快捷鍵時，各次錄音的音訊必須獨立。 | 單一錄音工作持有控制權，直到送完終止標記或清理取消狀態。音訊回呼只屬於進入回呼時的錄音，該次錄音停止接收後即捨棄晚到的資料。在上一段仍持有控制權時，新錄音觸發會略過，受攔截的短按仍照常補發。 |
| 麥克風遺失樣本時，使用者須知道錄音失敗。 | PortAudio 輸入溢位與本機佇列溢位都代表錄音不完整。終止傳輸並清理此次錄音，讓下一次從乾淨狀態開始。 |
| 聽寫須尊重使用者開始錄音時的目標視窗。 | Windows 開始錄音時記錄前景視窗控制代碼和程序 ID，自動輸出及設定的延遲 Enter 之前都重新檢查。略過或無法自動輸出時，仍可從托盤的 **複製結果** 取回逐字稿。 |
| 模擬貼上須保留後續發生的剪貼簿寫入。 | 一般聽寫與 LLM 打字輸出使用同一個文字剪貼簿工具。原內容可讀取，而且剪貼簿仍由此次暫存文字占用時才還原。Windows 額外查核剪貼簿序號。 |
| 長錄音及大型訊息的伺服器負擔須可預期。 | PCM 以可變緩衝區累積，切片後移除已消耗的前綴，保留重疊音訊。送到 worker 的音訊建立不可變快照，跨程序傳遞的逐字稿結果也建立獨立快照。 |
| 終止標記須完成逐字稿並回傳音訊時長。 | 最末段空白或短到無須推論時也完成一次終結。根據實際樣本計算時長，重疊部分只計一次。相同文字共用格式化結果，時間戳與最終文字對應。 |

Windows 無法取得目標視窗身分時，逐字稿仍可透過托盤取回。視窗檢查的範圍是 Windows 最上層視窗。同一視窗內換分頁或輸入欄位時，視窗身分可能相同。目標應用程式決定是否接受模擬鍵入與貼上。剪貼簿工具處理文字介面讀取得到的內容。

進行中的錄音固定使用開始傳送時的 WebSocket。連線中斷後，Client 會自動重連，新錄音可使用新連線。Windows Server 的設定儲存會先取得檔案鎖，再處理並行提交。

WebSocket Client 沿用 JSON/base64 PCM 及既有結果欄位。檔案和 HTTP Client 沿用時長與時間戳欄位。進入推論程序的工作仍受伺服器接收及佇列上限約束。[伺服器架構](../architecture.md)

## 驗收與證據

| 操作 | 通過條件 | 證據 |
|---|---|---|
| 模擬傳送卡住，放開快捷鍵後立刻重按同一鍵或按另一個快捷鍵。取消及模擬輸入溢位後重做。 | 只有一個錄音工作取用佇列。晚到的音訊會捨棄，溢位會清理當次錄音，下一次可正常開始。 | 自動化回呼、佇列及錄音測試。另用 Windows 實機麥克風及兩組快捷鍵驗收。 |
| 在 Windows 編輯器聽寫，結果完成前切換視窗。再用較慢的 LLM 角色與延遲 Enter 重做。 | 新焦點視窗收不到自動文字或 Enter。能從托盤複製最新結果。焦點不變時，先收到一份結果，再收到設定的 Enter。 | 模擬前景視窗和輸出測試。另在 Windows 的純文字編輯器與瀏覽器驗收。 |
| 以可讀取的剪貼簿內容開始貼上，在還原前由外部寫入剪貼簿。 | 暫存內容未被改動時會還原。外部寫入會保留，在 Windows 重新寫入相同文字也算一次新寫入。 | 剪貼簿序號與內容測試，另在 Windows 實機操作。 |
| 以 50 毫秒幀及大型訊息傳送同一段 PCM，包含整段邊界、重疊、空終止標記及短於 100 毫秒的尾段。 | 相同分段條件下，佇列內的 PCM、偏移、順序與終止旗標一致。只產生一份最終結果，涵蓋完整音訊時長，並保有對應的文字與時間戳。 | 合成 WebSocket、worker、檔案及 HTTP 契約測試。 |
| 將中間結果放入佇列，並在 IPC 序列化或派送期間處理後續音訊。 | 先進佇列結果的文字與時間戳維持一致，下一個工作與仍連線的其他 Client 各自處理。 | Worker 與結果派送的回歸測試。 |

從專案根目錄依開發流程執行自動化測試。完成驗收後，在討論 issue 記錄 commit、指令、工作負載與結果，另列 Windows 硬體、麥克風和應用程式的實機結果。[開發流程](../development.md) · [V3 功能討論 #29](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/29)

### 本輪桌面與容器測試情境

| 情境與前置條件 | 操作 | 預期結果與覆蓋 |
|---|---|---|
| 首次設定，兩個位址的連線測試會在不同時間完成 | 測位址 A，改填 B，再測 B，最後才讓 A 回應 | 畫面顯示 B 的位址及結果。Tk 自動化測試模擬晚到的回應。 |
| 已儲存 USB 麥克風，拔除後再打開設定 | 按「只測麥克風」，重新整理裝置、選取目前麥克風，再勾選本機回放重測 | 設定頁指出找不到的裝置，選好後可錄音、回放或停止。Linux 測過虛擬音訊輸出，Windows 實體收音和喇叭仍需人工確認。 |
| 桌面 Client 已啟動，打開兩個可輸入文字的視窗 | 在 A 開始聽寫，放鍵後切到 B，再完成另一筆。從托盤「最近逐字稿」選回第一筆、編輯並複製 | B 不應收到意外輸入。第一筆仍可取回，手動貼上應與編輯文字相符。清空後重新開啟清單應為空。焦點與剪貼簿用模擬物件測試，Tk 面板用虛擬顯示器操作，跨應用上屏須在 Windows 實機重跑。 |
| 空白 Linux 模型卷，本機已建置 V3 映像 | 用已知短句執行 `smoke_musci.sh`，腳本第二次在停用網路的新容器重用模型卷 | 兩次啟動都通過 readiness，三種 HTTP 格式都包含指定字句。詳見[容器測試指令](qwen-gguf-override.md#重跑容器驗收)。 |
| 官方 Qwen 已安裝 | 改用 Musci，再切回官方 Qwen。每種模型備妥後，各自斷網重啟一次 | 每次切換都先移除舊的受管權重，再取得選定的一套。權重與執行庫都在本機時，可離線重啟。 |
| 舊版模型卷留有多套受管權重 | 啟動時指定其中一套已安裝的模型 | 清除其他受管權重與模型壓縮檔，已驗證的選定權重可直接沿用。 |
| 模型卷已有使用者自備的 `Qwen3-ASR/custom.gguf` | 切回官方 Qwen，檢查兩個卷，再切回 `local` | 官方 Qwen 啟用時，自備檔只留在匯入卷。切回 `local` 後，還原的檔案內容與原檔一致。 |
| 切換時下載中斷或雜湊錯誤 | 恢復連線或修正來源與 SHA-256，然後重啟 | 下載失敗的檔案不會成為使用中的權重。重試成功後，選定權重與執行庫都在本機即可離線重啟。 |

在測試容器的專案根目錄執行 `python -B -m unittest discover -s docker/server/tests`。桌面測試可在具備 Tk、Xvfb 與 lifecycle 測試依賴的 Linux 環境執行下列指令。Windows 實機請用自行建立的無敏感內容短句，記下快捷鍵、麥克風和兩個目標程式，以便重現。

```sh
xvfb-run -a python -B -m unittest scripts.tests.test_client_settings scripts.tests.test_client_settings_ui scripts.tests.test_client_review scripts.tests.test_transcript_history
```

### 效能

一段 64 秒、16 kHz、單聲道 float32 音訊，以每 50 毫秒一幀傳送時，會收到 1,280 個 3,200 位元組的區塊。如果每次串接不可變 `bytes` 都複製累積內容，總複製量約 2.62 GB，而原始片段只有 4.096 MB。從專案根目錄執行 `python -B -m scripts.benchmark_ws_buffer`。首次 Windows 實測以七輪取中位數，處理 4,096,000 位元組、保留四秒重疊的緩衝操作從 651.20 毫秒降至 8.28 毫秒。此數值涵蓋緩衝操作。後續可記錄例行麥克風幀與能一次產出多個切片的大型檔案訊息的耗時及記憶體峰值。[基準程式](../../scripts/benchmark_ws_buffer.py)

桌面端以同一個本機單調時鐘量測鬆鍵到輸出。依模型、裝置及輸出模式分別回報冷啟動與暖機後的中位數與 P95，並記錄結果到達及輸出時間，定位伺服器及傳輸等待與客戶端輸出延遲。比較延遲時也檢查中文字符錯誤率、英文詞錯誤率及中英混合錯誤率，並另查句首、句尾及切片邊界有無漏音節。[Common Voice 臺灣華語](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) · [ASCEND 中英混說](https://github.com/HLTCHKUST/ASCEND)

TUI 提供 F2 伺服器設定，可檢視執行值、重啟後的值及環境覆寫，並處理並行修改。比較模型候選時，以同一份臺灣華語與中英混說語料量測。[TUI 指南](tui.md) · [ASR 研究](v3-asr-research.md) · [ASR 評測](asr-benchmark.md)

## 設計參考與後續實驗

[V3 後續功能評估](../reports/v3-feature-opportunities.md) 列出六個候選功能、開發順序及各自的驗收案例。近期可重現的桌面問題另有下列測試。

| 設定與操作 | 預期結果 |
|---|---|
| 把既有的 `meeting.txt` 放在 `meeting.wav` 旁，關閉 `file_save_txt`、開啟 SRT，再轉錄音檔。 | 同名筆記的內容與編碼逐位元保留，仍會產生有時間碼的 SRT。開啟 TXT 輸出時，該路徑用來寫逐字稿。 |
| 用同一筆麥克風聽寫，依序測試 `hot`（音近替換）與 `hot_rule`（自訂規則）的四種開關組合。 | 只有啟用的替換出現在輸出，最近逐字稿保留原始辨識文字。 |

從專案根目錄執行 `python -m unittest scripts.tests.test_subtitle_review scripts.tests.test_client_review`。整句漏辨與無人聲誤辨的測試資料格式見[辨識評測指南](asr-benchmark.md)。

Windows 首次設定以完成一段試講為目標。日後可從托盤回到同一頁，先單獨測麥克風，
或用尚未儲存的連線設定試講。辨識結果顯示在視窗內。外部應用程式的焦點與貼上仍需
另外在桌面驗收。[開始使用](getting-started.md#路徑-awindows-desktop) ·
[Superwhisper 的 Windows 麥克風檢查](https://superwhisper.com/changelog?platform=windows)

| 參考 | CapsWriter 的取捨 |
|---|---|
| [Handy](https://github.com/cjpais/Handy) · [OpenWhispr 逐字稿復原案例](https://github.com/OpenWhispr/openwhispr/issues/2676) | 後續輸出失敗時保有可取回的逐字稿。未來若試作切換錄音模式，保留現有 CapsLock 短按行為。 |
| [Speech Note](https://github.com/mkiol/dsnote#extra-features) · [Nerd Dictation](https://github.com/ideasman42/nerd-dictation) · [VoiceInk](https://github.com/Beingpax/VoiceInk) | 分別驗證明確取消、獨立複製與輸入動作，以及使用者主動啟用的應用程式角色。 |
| [PortAudio 回呼指引](https://portaudio.com/docs/v19-doxydocs/writing_a_callback.html) · [sounddevice 回呼旗標](https://python-sounddevice.readthedocs.io/en/latest/api/misc.html#sounddevice.CallbackFlags.input_overflow) · [Windows 剪貼簿序號](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getclipboardsequencenumber) | 保持回呼短小，將硬體溢位歸屬於該次錄音，還原文字時確認剪貼簿仍屬於此次貼上。 |
| [RealtimeSTT Server](https://github.com/KoljaB/RealtimeSTT/blob/master/docs/fastapi-server.md) · [RealtimeSTT 設定](https://github.com/KoljaB/RealtimeSTT/blob/master/docs/configuration.md) · [Silero VAD](https://github.com/snakers4/silero-vad) · [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | 先量測延遲與佇列。獨立試驗 VAD 時，比較有無前置緩衝和尾端補齊的句緣音節，並沿用手動鬆鍵完成聽寫。 |
| [FunASR 雙遍協定](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md) · [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) · [Whisper-Streaming](https://github.com/ufal/whisper_streaming) · [SimulStreaming](https://github.com/ufal/SimulStreaming) | 透過選用功能試作有限視窗的即時預覽，區分穩定文字、可更新的暫定文字與最終結果。量測延遲與混合語言準確率後，再評估擴充公開協定。 |
| [sherpa-onnx WebSocket 模式](https://k2-fsa.github.io/sherpa/onnx/websocket/index.html) · [Qwen3-ASR 串流](https://github.com/QwenLM/Qwen3-ASR#streaming-inference) | 評估即時預覽引擎時保留檔案轉錄的對齊路徑。Qwen3-ASR 官方串流模式需要 vLLM，且省略對齊時間戳。 |

各項實驗應使用同一基線與目標硬體。測試場景涵蓋臺灣華語、中英混說、按下即開口、說完即鬆鍵、長停頓及長段聽寫，並記錄每次測量的設定、模型、驅動程式與硬體。
