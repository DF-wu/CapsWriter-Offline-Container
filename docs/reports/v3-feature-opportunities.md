# CapsWriter V3 功能機會評估

2026-12-01 以 V3 分支的 `fe0b316` 為基準，優先考慮 Windows 桌面聽寫，以及由 Evergarden 的 RTX 3080 執行 Musci Q8_0、自動偵測中英混說的使用者。現有托盤能編輯與複製最近十筆逐字稿，設定頁能試講和回放，server 已能閒置卸載，辨識評測已有 CER、WER 與 MER。以下優先順序是開發建議。[V3 驗收](../zh-TW/v3-readiness.md) · [先前提案與決策](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/29)

## 建議的開發順序

| 順序 | 功能與現有缺口 | 第一版範圍與驗收情境 |
|---|---|---|
| 1 | **從失敗紀錄重辨識**。目前最近逐字稿會略過空結果，無法在面板看到那次失敗。 | 在已有完整本機錄音的前提下顯示失敗原因、播放與手動重試。模擬 server 已收到完整音訊後斷線，重連後連按兩次重試只送一份；結果回到原紀錄，切換視窗時不會誤貼。關閉錄音保存、取消或音訊不完整時，面板分別說明。 [歷史紀錄](../../fork_client/transcripts.py) · [錄音生命週期](../../core/client/audio/recorder.py) · [Wispr Flow 的復原流程](https://docs.wisprflow.ai/articles/2503460374-retry-failed-transcriptions) |
| 2 | **從逐字稿建立中英專名訂正**。已有托盤熱詞、規則檔和逐字稿編輯器，缺少從一筆訂正進入詞庫的操作。 | 選取錯詞與正確寫法，預覽受影響的句子，確認後存入個人詞庫，可撤銷。以 `C++`、`C#`、`API Gateway` 驗證字面替換、近似但不應替換的反例與重啟後套用。模型提示詞和轉錄後的固定替換分別標示。用 Evergarden 同一組中英錄音比較 MER、專名命中與誤替換。 [逐字稿面板](../../fork_client/transcript_window.py) · [熱詞使用說明](../热词功能如何使用.md) · [Talkey 的訂正操作](https://talkey.genz.tw/notes/fix-voice-typos) |
| 3 | **在診斷頁顯示本次實際使用的模型、GPU 與載入狀態**。現在兩條 Qwen 路徑都能對外顯示同一個模型家族。 | 由 worker 回報已驗證的後端、模型別名、常駐／已卸載與最近一次載入耗時，供已驗證身分的操作者查看。設三秒卸載後反覆查詢，CUDA 程序應持續缺席；兩筆音訊同時抵達時應只看到一次載入。客戶端的鬆鍵至上屏時間另以同一個單調時鐘測量。 [Worker 載入](../../core/server/worker/worker.py) · [HTTP readiness](../../fork_server/http_api/api.py) · [Ollama 執行中模型查詢](https://docs.ollama.com/api/ps) |
| 4 | **讓字幕校稿者知道時間碼的來源**。檔案管線會嘗試強制對齊，也有按時長均分的估算路徑，現有字幕輸出未顯示這個差別。 | 在詳細 JSON 和校稿畫面標記片段的原生、對齊或估算來源，保留一般 SRT/VTT 的可讀性。以含長停頓、英文縮寫和數字的中英短片測試，在有／無對齊器時核對標記、時間單調性與實際聲音位置，再加入點擊跳播。 [辨識管線](../../core/server/worker/pipeline.py) · [字幕格式化](../../fork_server/http_api/openai_formatter.py) |
| 5 | **CLI 批次檔案中斷續跑**。多檔輸出已會檢查撞名並逐檔寫入，整批重跑時仍會重新送出已完成的檔案。 | 提供選用的續跑紀錄。A 完成、B 失敗、C 未執行時重啟，只重新處理 B、C。若音檔、辨識設定或輸出已變更，應提示並保留手改成果；驗證程式不將 API 金鑰寫入紀錄。 [CLI 批次與寫檔](../../client/cli/capswriter_cli.py) |
| 6 | **單次私密聽寫**。目前裝置端的音檔、日記、角色 Markdown、逐字稿歷史和伺服器日誌各有自己的處理路徑。 | 錄音開始前可明確選擇私密模式並看到狀態。以唯一測試字串走完一般和 LLM 角色入口，驗證同一筆沒有呼叫外部 LLM、沒有保存音檔或內容，下一次普通聽寫依原設定執行。需要桌面、協定與 server 共同支援，先定義跨版本行為再提供開關。 [桌面輸出與日記](../../core/client/output/result_processor.py) · [既有隱私政策](../../core/server/privacy.py) |

若只排一輪，先做第 1、2 項。兩項共用最近逐字稿面板，分別處理「整句沒有回來」與「專名每次都要改」。第 3 項可獨立交付給使用共用 GPU 的部署。即時預覽仍適合作為實驗，先量首次穩定文字、暫定文字改寫次數及放鍵至上屏 P95，再決定是否改動公開串流協定。 [既有串流提案與驗收](../zh-TW/v3-readiness.md)

## 中英混合聽寫的研究與實測依據

- **英文術語的回歸評測。** ASCEND 的華英混說語料中，約七成句內英文片段只有一兩個詞，常見例子包括 `ai` 和 `smart phone`。作者以中文字和英文詞為單位計算混合錯誤率（MER）。評估技術聽寫時，可沿用 MER 比較整句，再單列指定術語的完整命中率，以便看出哪個縮寫或產品名出錯。[ASCEND 原論文，第 5、6 節](https://aclanthology.org/2022.lrec-1.788.pdf#page=6)
- **字幕時間戳的可靠度。** Qwen 團隊用獨立的強制對齊模型將逐字稿對回音訊，以預測時間與參考標註的平均絕對差（AAS，毫秒）評量精度。表 9 分列人工標註的原音、加噪、長錄音拼接及跨語言拼接，可作為 Musci 路徑另行驗證時間戳的依據。[Qwen3-ASR 技術報告，第 4.1、4.6 節](https://arxiv.org/html/2601.21337v1)
- **服務就緒與模型駐留狀態。** 本專案在 Evergarden 的 RTX 3080 上以 Musci Q8_0 自動辨識同一段 4.03 秒華英錄音。模型閒置卸載後，`/ready` 仍回應 200，GPU 上已無該容器的程序。三輪單筆請求從上傳到收到逐字稿的中位數，重新載入時為 1.45 秒，模型已駐留時為 0.20 秒。[Evergarden 逐次量測](evergarden-musci-q8-idle.json)
- **中斷後按段恢復。** FFmpeg 的 `segment` 可將錄音分檔，並輸出 CSV，逐段記錄檔名與起訖秒數。若另外保存哪些片段已完成轉錄，恢復時即可依清單定位待處理的音訊。[FFmpeg 分段輸出文件](https://ffmpeg.org/ffmpeg-formats.html#segment_002c-stream_005fsegment_002c-ssegment)
