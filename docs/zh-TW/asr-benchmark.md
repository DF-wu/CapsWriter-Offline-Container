# 用自己的音訊評測語音辨識

把同一組檔案送到兩個 CapsWriter Server，比較文字錯誤率和完整 HTTP 請求時間。使用經同意的音訊和核對過的參考稿，將臺灣華語、英語和中英混說分開觀察，涵蓋背景雜音、專有名詞和長停頓。公開語料可參考 [Common Voice 臺灣華語](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) 與 [ASCEND 中英對話](https://github.com/HLTCHKUST/ASCEND)。

## 執行比較

為各 Server 設定欲比較的模型、裝置與解碼參數。兩個端點都需接受 `verbose_json` 格式。從專案根目錄執行即可，工具只需要 Python 3.10–3.12 標準函式庫。 [轉錄 API](openai-api.md)

建立 UTF-8 JSON Lines 清單，每行對應一段音訊。音檔可填絕對路徑或相對於清單目錄的路徑。`language` 是送給每個端點的選用語言提示，測試自動偵測時可省略。如果 Python 無法讀取本機 WAV 時長，可填 `duration_seconds`，讓各端點共用相同音訊時長。

```jsonl
{"id":"taiwan-01","audio":"audio/taiwan-01.wav","reference":"今天要整理會議紀錄","metric":"cer","language":"zh"}
{"id":"english-01","audio":"audio/english-01.wav","reference":"Open the editor","metric":"wer","language":"en"}
{"id":"mixed-01","audio":"audio/mixed-01.flac","reference":"用 CapsWriter 開啟 terminal","metric":"mer","duration_seconds":2.4}
```

各端點需要 API key 時，可用環境變數分別提供。PowerShell 與 POSIX shell 可使用同一條命令。

```text
python -m scripts.benchmark_asr corpus.jsonl --endpoint baseline=http://127.0.0.1:6017 --endpoint candidate=http://127.0.0.1:7017 --key-env baseline=CAPS_BASELINE_KEY --key-env candidate=CAPS_CANDIDATE_KEY --warmup 2 --repeat 3
```

請求預設使用協定模型 ID `whisper-1`。若端點支援另一個 ID，以 `--model candidate=MODEL_ID` 指定。CapsWriter 的推論引擎由 Server 選擇。

## 讀取報告

- **CER、WER 與 MER。** 評分會正規化 Unicode 和大小寫，並忽略標點。CER 按字元計算，WER 按詞計算，中英混說 MER 以每個漢字和其他文字的一個詞為單位。錯誤率為編輯距離總和除以參考單位總和，僅計入所有端點均成功的試次。參考稿請採用欲檢測的繁簡與數字寫法。
- **延遲與即時因子。** p50 與 p95 採最近秩法，按每個端點的成功請求計算。時間涵蓋讀檔、上傳、伺服器處理、下載及 JSON 解碼。即時因子是請求耗時除以清單或本機 WAV 的音訊時長。1.0 表示兩者相等，時長未知的試次從該分布略過。
- **涵蓋率。** 工具循序測試，每段和每輪輪替第一個端點。暖機依清單順序循環，暖機資料不計入統計。若任何請求失敗，程式仍輸出含案例 ID、分數及失敗代碼的 JSON，並回傳結束碼 1。分享前請確認案例 ID 和端點名稱適合公開。

連同報告記下硬體、模型修訂、解碼參數、音訊清單、語言提示與暖機條件。要檢查冷啟動和暖機差異，請分兩次執行。鬆鍵到上屏的延遲與即時預覽穩定性須獨立量測。 [V3 驗收項目](v3-readiness.md)
