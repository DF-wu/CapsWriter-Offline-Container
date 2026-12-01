# 用自己的音訊評測語音辨識

把同一組檔案送到兩個 CapsWriter Server，比較文字錯誤率和完整 HTTP 請求時間。使用經同意的音訊和核對過的參考稿，將臺灣華語、英語和中英混說分開觀察，涵蓋背景雜音、專有名詞和長停頓。公開語料可參考 [Common Voice 臺灣華語](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) 與 [ASCEND 中英對話](https://github.com/HLTCHKUST/ASCEND)。

## 執行比較

為各 Server 設定欲比較的模型、裝置與解碼參數。兩個端點都需接受 `verbose_json` 格式。從專案根目錄執行即可，工具只需要 Python 3.10–3.12 標準函式庫。 [轉錄 API](openai-api.md)

建立 UTF-8 JSON Lines 清單，每行對應一段音訊。音檔可填絕對路徑或相對於清單目錄的路徑。`language` 是送給每個端點的選用語言提示，測試自動偵測時可省略。如果 Python 無法讀取本機 WAV 時長，可填 `duration_seconds`，讓各端點共用相同音訊時長。

```jsonl
{"id":"taiwan-01","audio":"audio/taiwan-01.wav","reference":"今天要整理會議紀錄","metric":"cer","language":"zh"}
{"id":"english-01","audio":"audio/english-01.wav","reference":"Open the editor","metric":"wer","language":"en"}
{"id":"mixed-01","audio":"audio/mixed-01.flac","reference":"用 CapsWriter 開啟 terminal","metric":"mer","duration_seconds":2.4}
{"id":"room-tone","audio":"audio/room-tone.wav","case_type":"silence"}
```

有人聲的錄音預設為 `case_type: "speech"`，需提供參考稿及計分方式。安靜房間、鍵盤聲等無人說話的錄音可設為 `case_type: "silence"`，省略 `metric`，`reference` 可省略或填空字串。這個標記只供本機評分使用。

各端點需要 API key 時，可用環境變數分別提供。PowerShell 與 POSIX shell 可使用同一條命令。

```text
python -m scripts.benchmark_asr corpus.jsonl --endpoint baseline=http://127.0.0.1:6017 --endpoint candidate=http://127.0.0.1:7017 --key-env baseline=CAPS_BASELINE_KEY --key-env candidate=CAPS_CANDIDATE_KEY --warmup 2 --repeat 3
```

請求預設使用協定模型 ID `whisper-1`。若端點支援另一個 ID，以 `--model candidate=MODEL_ID` 指定。CapsWriter 的推論引擎由 Server 選擇。

## 讀取報告

- **CER、WER 與 MER。** 評分會正規化 Unicode 和大小寫，並忽略標點。CER 按字元計算，WER 按詞計算，中英混說 MER 以每個漢字和其他文字的一個詞為單位。錯誤率為編輯距離總和除以參考單位總和，僅計入所有端點均成功的試次。參考稿請採用欲檢測的繁簡與數字寫法。
- **延遲與即時因子。** p50 與 p95 採最近秩法，按每個端點的成功請求計算。時間涵蓋讀檔、上傳、伺服器處理、下載及 JSON 解碼。即時因子是請求耗時除以清單或本機 WAV 的音訊時長。1.0 表示兩者相等，時長未知的試次從該分布略過。
- **整段漏字與無聲誤辨。** 第 2 版報告的 `blank_speech` 統計有說話卻回傳空字串或全空白的次數。`silence_false_activations` 統計無人聲卻回傳可見內容的次數，純標點也算。兩者各以該類別中所有端點都成功的試次數 `matched_trials` 為分母。分母為零時，比例為 `null`。整段漏字仍照常計入 CER、WER 或 MER 的刪除錯誤。無人聲錄音的參考詞數為零，因此略過這三項文字誤差率。
- **逐筆結果。** `classification` 區分有說話且有輸出（`speech_text`）、整段空白（`blank_speech`）、無人聲也無輸出（`correct_silence`）及無聲誤辨（`false_activation`）。失敗請求保留錯誤代碼，分類為 `null`。例如，兩段人聲與兩段無人聲在各端點都成功，某端點漏掉一整句，又在一段無人聲錄音回傳文字，兩項比例就各為 1/2。人聲辨識成錯字但有輸出時，歸為 `speech_text`，錯字反映在文字誤差率。
- **涵蓋率。** 工具循序測試，每段和每輪輪替第一個端點。暖機依清單順序循環，暖機資料不計入統計。若任何請求失敗，程式仍輸出含案例 ID、分數及失敗代碼的 JSON，並回傳結束碼 1。分享前請確認案例 ID 和端點名稱適合公開。

連同報告記下硬體、模型修訂、解碼參數、音訊清單、語言提示與暖機條件。要檢查冷啟動和暖機差異，請分兩次執行。鬆鍵到上屏的延遲與即時預覽穩定性須獨立量測。 [V3 驗收項目](v3-readiness.md)

## axolotl 實測

2026-12-01 在同一台 Linux x86-64 主機，用八段共 25.43 秒的公開人聲比較兩條 CPU 路徑。兩個容器都限制為 6 vCPU，`CAPSWRITER_NUM_THREADS=4`。使用提交 `496099c`、預設解碼參數、自動語言偵測。每個端點先用第一段暖機一次，每段正式測一次，輪替端點先後順序。[逐筆 JSON](../reports/axolotl-musci-q4k-20261201.json)

| 模型與執行方式 | 臺灣華語 CER | 中英混說 MER | HTTP 中位數 | HTTP P95 | 成功 |
|---|---:|---:|---:|---:|---:|
| 官方 Qwen3-ASR-1.7B，ONNX + Q5_K | 1/30（3.33%） | 10/34（29.41%） | 5.66 秒 | 7.45 秒 | 8/8 |
| Musci，CrispASR 完整 Q4_K | 1/30（3.33%） | 11/34（32.35%） | 3.42 秒 | 5.23 秒 | 8/8 |

在這八段裡，Musci 回應較快，混說多一個編輯錯誤。模型、量化和執行引擎同時改變。八筆的 P95 是最慢一筆，主機也有其他工作負載。這組結果適合檢查兩條路徑是否可用；泛化到日常聽寫的準確度與延遲，仍需更多語者、長句和實體桌面量測。

重現時使用下列固定修訂、從零起算的列號，依表列順序建立清單。保留來源音檔和參考文字，`duration_seconds` 取自 `ffprobe`，略過 `language`。執行上方命令時指定 `--warmup 1 --repeat 1`。

| 來源與授權 | 設定 / split / 列號 | 參考欄位與計分 |
|---|---|---|
| [Common Voice 25 zh-TW，CC0](https://huggingface.co/datasets/OpenFormosa/common_voice_25_zh-TW/tree/9e969df60ad63f812b68a755581c961bc967673d) | `default/test`，0、1、2、3 | `sentence`，CER |
| [ASCEND，CC BY-SA 4.0](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424) | `main/test`，4、9、28、55 | `transcription`，MER；前四筆同時含漢字與至少兩個連續英文字母的錄音 |
