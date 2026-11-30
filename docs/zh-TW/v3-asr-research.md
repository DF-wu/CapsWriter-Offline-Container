# CapsWriter V3 語音辨識研究

繁體中文 · [English](../en/v3-asr-research.md) · [V3 設計與驗收](v3-readiness.md)

查核日期為 2026 年 12 月 1 日。目標情境是 Windows 按鍵聽寫，使用者在同一句中切換臺灣華語與英文。以 Windows CPU 和實際部署的本機伺服器 GPU 分別驗證。分開記錄句首與句尾是否收錄完整、最終文字是否正確、以及鬆鍵至逐字稿送出的時間。

## 模型與執行環境候選

| 候選 | 發布方提供的證據 | CapsWriter 實驗 |
|---|---|---|
| **CapsWriter 既有引擎** | 專案支援 SenseVoice Small ONNX、Paraformer ONNX、Fun-ASR-Nano ONNX/GGUF 與 Qwen3-ASR-1.7B ONNX/GGUF。檔案可選用 Qwen3 強制對齊。SenseVoice 是非自迴歸基準，Fun-ASR-Nano 支援熱詞與本機解碼。Qwen3 原始權重採 Apache 2.0，官方串流路徑使用 vLLM 且省略時間戳。SenseVoice 發布方指定獨立的模型授權。 | 先測專案現有權重，記錄版本雜湊、設定、執行後端及後處理開關。以同一批音訊測試有無熱詞的最終結果，另驗證檔案時間戳。 [專案模型設定](../../config_server.py) · [SenseVoice 權重](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [Fun-ASR-Nano 權重](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) · [Qwen3 權重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [Qwen3 串流](https://github.com/QwenLM/Qwen3-ASR#streaming-inference) |
| **Breeze ASR 25** | 聯發科技基於 Whisper-large-v2 微調，涵蓋臺灣華語、句內中英混說及字幕。Apache 2.0 模型卡回報 ASCEND-MIX 誤差為 16.38，原始 Whisper-large-v2 自動語言基準為 21.01。 | 優先比較在地準確率。在隔離 GPU 服務執行原作者的離線 Transformers 範例，先透過相同 HTTP 介面比較最終文字，再試較小的匯出格式。用臺灣地名、技術術語檢查格式和時間戳。 [模型卡與評測](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) |
| **FireRedASR2S** | 2026 年 3 月論文介紹可組合的語音辨識、VAD、語言識別和標點流程，涵蓋華語、方言、英文與混說。AED 權重宣告 Apache 2.0。 | 用 AED 作為另一個離線品質參考。另試串流 VAD 與句首／句尾補齊，保持手動鬆鍵決定結束。檢查被 VAD 吃掉的頭尾音節。 [論文](https://arxiv.org/abs/2603.10420) · [專案](https://github.com/FireRedTeam/FireRedASR2S) · [AED 權重](https://huggingface.co/FireRedTeam/FireRedASR2-AED) |
| **串流 Zipformer 與雙遍 Paraformer** | sherpa-onnx 文件列有小型雙語串流 Zipformer，該權重模型卡為 Apache 2.0。FunASR 提供線上、離線與雙遍協定。另有 75.5M 臺灣華語／英文微調模型，可直接輸出繁體字，發布者因訓練音訊來源將用途限定為研究。 | 先以 sherpa-onnx 文件中的雙語模型建立 Windows CPU 預覽基準，獨立評估繁體轉換。產品部署實驗採用授權和來源符合打包需求的權重。 [sherpa-onnx 模型](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) · [雙語權重](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t) · [FunASR 雙遍協定](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md) · [臺灣華語研究模型](https://huggingface.co/Luigi/x-asr-zh-tw-en-streaming-ft75m) |
| **Confucius4-R2T2 與 X2Streaming-ASR** | 2026 年 11 月 R2T2 論文以 Qwen3-ASR-1.7B 訓練最長穩定前綴，公開 vLLM、可選 llama.cpp 解碼及 WebSocket 範例。程式採 Apache 2.0，權重採 NetEase 模型授權。X2Streaming-ASR 4B 採自適應只追加提交，權重為 Apache 2.0。其中文測試集平均發字延遲為 32–109 毫秒，從強制對齊的字尾起算，同表的第 95 百分位為 320–480 毫秒。 | 先以原廠參考堆疊測試，從 Client 量測首次穩定預覽與鬆鍵至定稿。預覽與定稿分開，只有定稿能觸發上屏。每段錄音維護自己的狀態及有界音訊、工作佇列，取消時清除狀態。 [R2T2 論文](https://arxiv.org/abs/2611.06043) · [R2T2 執行環境與授權](https://github.com/netease-youdao/Confucius4-R2T2) · [X2Streaming-ASR 結果](https://github.com/X-Square-Robot/X2Streaming-ASR) · [X2Streaming-ASR 權重授權](https://github.com/X-Square-Robot/X2Streaming-ASR/blob/main/MODEL_LICENSE.md) |
| **NVIDIA Parakeet CTC zh-TW** | NVIDIA Speech NIM 支援矩陣列出 `parakeet-ctc-0.6b-zh-tw`，支援臺灣華語與英文混說的串流及離線轉錄。基礎串流設定表列 4.9 GB GPU 記憶體，ASR NIM 平臺本身至少需要 16 GB VRAM 與運算能力 8.0。臺灣模型的 WSL2 支援狀態為不支援。名稱相近的 Parakeet TDT v3 模型卡則列出歐洲語言。 | 硬體與 NIM 散布條款符合部署需求時，用指定的 CTC 版本建立對照服務，透過本機轉接層進行同批比較。 [NIM 支援矩陣](https://docs.nvidia.com/nim/speech/26.11.0/reference/support-matrix/asr.html#parakeet-0-6b-ctc-taiwanese-mandarin-english) · [TDT v3 模型卡](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) |

## 產品設計實驗

- 分開呈現連線、模型就緒與麥克風可用狀態。顯示實際會開啟的輸入裝置，在記憶體中做短時間測試，提供音量或裝置錯誤。先測冷啟與暖機延遲，再決定是否保留裝置開啟。OpenWhispr 在 Windows 啟動時解析麥克風，並在本機路徑使用原始 16 kHz 音訊。Handy 公開麥克風電平顯示、錄音尾端漏音修正，以及擷取程序停止後的恢復機制。 [OpenWhispr 更新](https://github.com/OpenWhispr/openwhispr/releases) · [Handy 更新](https://github.com/cjpais/Handy/releases)
- 由鬆鍵確認結束。把預錄與尾端補齊納入 VAD 和預覽實驗。有界管理佇列，允許預覽文字更新，保留送出失敗時可複製的定稿。視窗切換維持禁止自動 Enter 的行為。 [FunASR 雙遍協定](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md) · [V3 輸出需求](v3-readiness.md#需求與設計)
- 測試前固定權重、執行環境版本及校驗值。在用後清理的隔離環境準備權重，準備完成後關閉對外網路再量測。使用既有經認證的 HTTP 介面或本機相容轉接層。測私人錄音時避免記錄原始文字，只回報彙總結果。 [CapsWriter API 設定](openai-api.md)

## 驗收量測

所有端點使用同一份資料清單和計分規則。使用 Common Voice 27.0 zh-TW 測試語音（CC0-1.0）、ASCEND 的香港華語／英語自然交談獨立測試集（音訊為 CC BY-SA 4.0），以及取得同意、依說話者分割的臺灣語音。涵蓋英文術語、數字、地名、短指令、句中停頓、背景噪音和貼近快捷鍵邊界的語音。標記訓練資料與測試集已知或可能重疊的情況。依 Common Voice 發布條款直接從官方取得錄音。 [Common Voice zh-TW](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) · [ASCEND 資料集卡](https://huggingface.co/datasets/CAiRE/ASCEND)

分開計算華語字元錯誤率、英文詞錯誤率及以漢字和英文單字計數的混合錯誤率。另計使用者實際看到的繁體輸出字面分數，以及熱詞召回與近音誤觸。短錄音及長錄音分別回報請求時間與鬆鍵至送出的 p50、p95。以同一個 Client 單調時鐘記錄首次穩定預覽，並記載即時率、峰值記憶體、失敗率、佇列深度、final 的順序與樣本數。用現有引擎定出基線，候選須在相同硬體達到在地品質、延遲與相容性目標才進入採用評估。 [V3 效能基準與驗收](v3-readiness.md#效能)