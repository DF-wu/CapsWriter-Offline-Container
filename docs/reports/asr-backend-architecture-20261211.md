# CapsWriter 推論後端與聽寫架構研究

查核日期為 2026-12-11（臺灣時間）。CapsWriter 基線為 `fork-v3.0.1`（`26fab79`），優先情境為 Windows 快捷鍵聽寫、臺灣華語與句內中英混說，另涵蓋 Linux 伺服器、HTTP 上傳和檔案字幕。報告查核原始碼、上游固定版本和既有實測，候選後端的速度、品質與硬體相容性仍待同場實測。[現行架構](../zh-TW/architecture.md) · [既有模型研究](../zh-TW/v3-asr-research.md)

## 建議

值得漸進重構。**先沿用現有 CrispASR 接法，把推論執行環境從 CapsWriter 的工作會話抽離，再讓雙語 Zipformer 驗證即時預覽。** CrispASR 是完整 Qwen GGUF 定稿的第一個候選，sherpa-onnx Zipformer 是 Windows CPU 串流的第一個候選。兩條實驗可各自驗收。若單一後端已達到當地語音品質和延遲門檻，只需部署一套模型。只有預覽確實改善體驗且資源足夠時，才值得同時常駐預覽及定稿模型。

對使用者而言，先處理三件事。**一句話放開快捷鍵後，多久能送到原視窗、錄音時能否看到穩定的預覽、失敗時能否立即知道原因並取回已有的定稿。** 換推論執行環境能改善其中的解碼時間及冷啟動，另外兩項需要明確的錄音會話、用戶端狀態和輸出規則。

## 現有切點與實測基線

- **已經有推論介面和隔離程序。** `EngineFactory` 將既有 Qwen3-ASR 1.7B、Fun-ASR-Nano 和選用完整 Qwen GGUF 接到 `BaseASREngine`。完整 GGUF 走現成的 `QwenFullGGUFEngine`，以私有 loopback HTTP 呼叫常駐 CrispASR `v0.8.55`，傳 WAV、`language`、`context` 等欄位。它會確認模型及 CUDA 初始化，管控逾時及程序回收。這條路徑今天只將文字交回管線。檔案可接既有強制對齊器，兩者都沒有時間碼時，管線會用字元數和時長產生估值。[引擎介面](../../core/server/engines/base.py) · [引擎工廠](../../core/server/engines/factory.py) · [CrispASR 轉接器](../../core/server/engines/qwen_full_gguf.py) · [版本設定](../../fork_server/qwen_override.py) · [辨識管線](../../core/server/worker/pipeline.py)
- **桌面音訊已逐幀送出，但推論以分段為單位。** 現行桌面聽寫分段預設 60 秒，重疊 4 秒，短句通常等到鬆鍵才提交尾段。Worker 每次辨識片段都重新 `create_stream()`，累積的是片段結果，桌面只用 final 觸發輸出。只換引擎，短句仍走原本的定稿時機。把分段一律縮到幾百毫秒會改變上下文及拼接條件，應以可保留狀態的預覽路徑另做實驗。[桌面錄音設定](../../config_client.py) · [WS 分段](../../core/server/connection/ws_recv.py) · [辨識管線](../../core/server/worker/pipeline.py) · [桌面輸出](../../core/client/output/result_processor.py)
- **CPU 已有替代路徑的初步證據。** axolotl 的八段音訊比較中，舊 Qwen3-ASR 1.7B ONNX＋Q5_K 和 Musci＋CrispASR Q4_K 的 HTTP 中位數分別為 5.66 秒和 3.42 秒，混說 MER 分別為 10/34 和 11/34。權重、量化和引擎都不同，應用這組資料確認可行性，另做控制變因實驗來判斷時間差來自哪裡。[測試條件與結果](../zh-TW/asr-benchmark.md#axolotl-實測) · [逐筆 JSON](axolotl-musci-q4k-20261201.json)
- **暖機及閒置策略直接影響手感。** Evergarden 的 RTX 3080 上，已有 Musci Q8_0、4.03 秒混說音訊的測試。暖機請求中位數約 0.20 秒，卸載後約 1.45 秒，實驗中可釋放約 3.71 GiB 顯存。兩項都是 HTTP 請求時間。桌面實驗還要量到前景視窗實際收到文字，並獨立記錄模型喚醒。[閒置與喚醒原始資料](evergarden-musci-q8-idle.json) · [鬆鍵至輸出驗收](../zh-TW/v3-readiness.md#效能)

## 可用後端

以下所稱即時音訊輸入，指使用者錄音期間即可持續餵入 PCM。實作還要看模型如何處理已收到的音訊。Zipformer 能逐塊沿用模型狀態。部分 Qwen 實作會重編碼累積音訊或等到視窗滿才解碼。上傳整個檔案後才逐段回傳文字的 SSE 適合長檔進度，短句錄音中預覽需要另一條輸入路徑。

| 後端與版本 | 可用能力 | CapsWriter 採用判斷 |
| --- | --- | --- |
| **CrispASR `v0.8.55`／`v0.8.58`** | Qwen3-ASR 完整 GGUF，可經常駐 multipart HTTP 傳 `context`。C/session 介面可辨識模型是滾動視窗、持續模型快取或文字前綴串流。Qwen3 的前綴路徑會重編碼累積音訊。`v0.8.58` 文件記載 HTTP 斷線會在下一個長音訊分片前停止。程式 MIT，發行有 Windows x64 CPU 及 Linux x64 CPU/CUDA 套件。[現行 pin 的 HTTP](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/docs/server.md) · [串流](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/docs/streaming.md) · [新版 HTTP](https://github.com/CrispStrobe/CrispASR/blob/v0.8.58/docs/server.md) · [發行](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.58) · [授權](https://github.com/CrispStrobe/CrispASR/blob/v0.8.58/LICENSE) | **優先做定稿。** 重用目前的私有子程序及設定，先以既有 pin 對照官方 1.7B 完整 checkpoint 與 Musci。比較檔案對齊、語言提示、偏置提示及喚醒。新版、Windows 打包和即時輸入各作獨立實驗。 |
| **sherpa-onnx `v2.0.4`** | Apache 2.0 程式及可用於實驗的雙語 Zipformer 權重。Windows 發行有 x64 CPU 串流程式，原生和 Python 介面有逐塊餵入、讀取結果及輸入結束。Zipformer 熱詞走 `modified_beam_search`，可在建立串流時提供。另有獨立的離線 Qwen3-ASR 0.6B INT8 匯出，1.7B 匯出由文件指向社群來源。[發行](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4) · [程式授權](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/LICENSE) · [雙語權重](https://huggingface.co/csukuangfj/k2fsa-zipformer-bilingual-zh-en-t) · [原生介面](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.4/sherpa-onnx/c-api/c-api.h) · [熱詞](https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html) · [離線 Qwen 匯出](https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/export.html) | **優先做 Windows CPU 預覽。** 先在辨識子程序透過 Python binding 驗證逐句狀態，依 CapsWriter 的鬆鍵時機結束。臺灣專名、句內轉語、頓點及繁體輸出達標後，再比較能否單獨定稿。離線 Qwen 則可作獨立的 ONNX 對照。 |
| **`0xShug0/audio.cpp v0.9.8`** | Apache 2.0 程式，有 Windows x64 CPU、Linux x64 CPU/CUDA、Vulkan 等發布包。支援 Qwen3-ASR 0.6B 和 1.7B，模型文件列出 1.7B HF 權重直讀。`/v1/audio/transcriptions/live` 可增量餵 PCM，該 Qwen 實作使用按時長切窗。離線模式可加 Qwen Forced Aligner，經 `/v1/audio/transcriptions/details` 取樣本級詞時間，multipart `prompt` 為辨識上下文。[發行](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.8) · [授權](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/LICENSE) · [Qwen 模型](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/docs/models/qwen3_asr.md) · [HTTP 契約](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/app/server/api.md#post-v1audiotranscriptionslive) | **第二個定稿候選。** 若想用同一執行環境管理轉錄與檔案對齊，先測最小離線配置。確認掛載或上傳負擔、時間碼換算、切窗等待及逾時行為。其伺服器的模型忙碌等待逾時只限制排隊時間。[伺服器設定](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/app/server/README.md#busy-timeouts) |
| **`nyosegawa/speech.cpp v0.16.0`** | MIT 程式。Qwen3-ASR 0.6B/1.7B，WAV HTTP 接受 `prompt`，Qwen 結果可給文字與語言。Realtime WS 接 24 kHz 單聲道 PCM16，可由 client 手動 commit，預覽重辨識累積音訊並取兩次相同前綴，完成時以整句 `completed` 更新。Qwen 需另做強制對齊。公開 Windows x64 包為 Vulkan，另有 Linux x64 純 CPU 和 Vulkan、macOS ARM64 Metal。[發行](https://github.com/nyosegawa/speech.cpp/releases/tag/v0.16.0) · [伺服器契約](https://github.com/nyosegawa/speech.cpp/blob/v0.16.0/docs/server.md) · [Qwen 模型](https://github.com/nyosegawa/speech.cpp/blob/v0.16.0/docs/models/qwen3-asr.md) | **Realtime 與桌面可攜性對照。** 即時路徑需由轉接層持續將 16 kHz float32 轉為 24 kHz PCM16。Windows 可用官方 Vulkan 包，也可另建純 CPU 包。適合測試手動 commit、預覽改字及 Vulkan。 |
| **`handy-computer/transcribe.cpp v0.6.0`／`ggml-org/whisper.cpp v1.9.6`** | `transcribe.cpp` 提供 Qwen3 0.6B/1.7B 的離線文字轉錄，也列有 Breeze ASR 25 及其 Whisper 路徑。`whisper.cpp` 為成熟的 Whisper 系列原生執行環境，提供時間碼和滑動視窗範例。Breeze ASR 25 權重基於 Whisper-large-v2，由聯發科技評估臺灣華語及中英混說。[transcribe.cpp 發行](https://github.com/handy-computer/transcribe.cpp/releases/tag/v0.6.0) · [Qwen 模型](https://github.com/handy-computer/transcribe.cpp/blob/v0.6.0/docs/models/qwen3-asr.md) · [Whisper 模型清單](https://github.com/handy-computer/transcribe.cpp/blob/v0.6.0/docs/models/whisper.md) · [whisper.cpp 串流範例](https://github.com/ggml-org/whisper.cpp/tree/v1.9.6/examples/stream) · [Breeze 模型卡](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) | **地方語音品質對照。** 優先測同一份臺灣技術術語／地名資料上的 Breeze 最終結果及字幕，再決定轉換或打包。 |
| **FunASR 官方 runtime／Qwen 參考堆疊／llama.cpp** | FunASR 提供線上、離線與雙遍協定，可參考先出預覽再定稿的交互。Qwen 官方以 Python/vLLM 實作前綴回滾串流，時間碼走另一路徑。ggml-org 也發布可由近期 `llama serve` 載入的新版 Qwen3-ASR GGUF，模型卡列出對 chat template 的版本要求。[FunASR 雙遍](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md) · [Qwen 官方實作](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py) · [llama.cpp 權重](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) · [模板版本要求](https://github.com/ggml-org/llama.cpp/pull/32571) | **參考或後續選項。** 用官方推論核對轉檔品質和提示語意。若部署已經維護 `llama-server`，量測它跑轉錄的能力及實際依賴，並與目前 repo 的分離式 b7798 解碼器分開驗證。 |

**實驗起點與整合成本。** CrispASR `v0.8.58` 內建的 `qwen3-1.7b` 指向官方 1.7B 的 Q4_K 轉檔。`context` 是提供給模型的文字提示，Zipformer 的熱詞則會改變搜尋分數。可先用固定修訂的 `2023-02-20` 雙語 Zipformer INT8 權重跑 Windows CPU。若用 CrispASR Realtime 測原版 Qwen 的錄音中預覽，`v0.8.58` 需啟用 `CRISPASR_QWEN3_STREAM=1`。`audio.cpp` 的 Qwen 會在視窗滿時獨立解碼，文件所列預設窗長為 30 秒，需另量短窗對首字與正確率的影響。`speech.cpp` 的 Windows 發行包需要 Vulkan loader，C ABI 則提供合作式取消，可在需要時量測取消所需時間。[CrispASR 權重登錄](https://github.com/CrispStrobe/CrispASR/blob/v0.8.58/src/crispasr_model_registry.cpp#L278-L285) · [CrispASR Realtime](https://github.com/CrispStrobe/CrispASR/blob/v0.8.58/docs/server.md#vllm-realtime-api-websocket) · [Zipformer 權重修訂](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/tree/98590b7ed6443e77b714204da2757d75e1a642f4) · [audio.cpp 切窗實作](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/src/models/qwen3_asr/session.cpp#L677-L770) · [speech.cpp Windows 需求](https://github.com/nyosegawa/speech.cpp/blob/v0.16.0/docs/install.md#requirements) · [speech.cpp C API](https://github.com/nyosegawa/speech.cpp/blob/v0.16.0/docs/c-api.md#L155-L214)

**另一個有狀態預覽候選是 Nemotron 3.5 ASR Streaming 0.6B。** NVIDIA 以 FastConformer/RNNT 保留編碼器快取，可用 80 至 1,120 毫秒區塊，並提供 NeMo-Speech.cpp 參考。模型卡將 `zh-CN` 列為廣泛涵蓋語言，權重採 OpenMDW 1.1。可用於第二輪比較串流延遲，採用前仍須驗證臺灣華語和句內混說。[NVIDIA 模型卡](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) · [原生執行環境](https://github.com/NVIDIA/NeMo-Speech.cpp)

**Tesla P4。** CapsWriter 已驗證分離式 Qwen 解碼器 b7798＋CUDA 11.8 的 `sm_61` 特定建置。CrispASR `v0.8.55` 的 Linux x64 CUDA 12.8 發行流程也指定 `61-real`，具備優先上機比較的條件。`audio.cpp v0.9.8` 的 Linux CUDA 發行包從 `sm_70` 或 `sm_75` 起，P4 需另測自建 CUDA 12.x 或 Vulkan。實際 CapsWriter 容器仍須查驗驅動、連結的函式庫、選到的裝置及完整轉錄。RTX 3080 的結果只覆蓋該硬體。NVIDIA 已在 CUDA 13 移除 Pascal 的離線編譯和工具包函式庫支援。[P4 現行基線](../tesla-p4.md) · [CrispASR 發行建置](https://github.com/CrispStrobe/CrispASR/blob/v0.8.55/.github/workflows/release.yml#L356-L406) · [audio.cpp 發行建置](https://github.com/0xShug0/audio.cpp/blob/v0.9.8/.github/workflows/release.yml#L378-L476) · [NVIDIA CUDA 支援](https://docs.nvidia.com/cuda/cuda-features-archive/index.html)

**套件與權重。** 部署記錄應分別標示執行環境、模型修訂、量化、實際裝置、CPU 指令集和發行包雜湊。完整 Qwen GGUF 與分離式解碼器 GGUF 使用不同載入方式，各框架的完整 GGUF 也要核對張量、tokenizer 與模板。再散布時按實際使用的模型及附帶函式庫查授權。Qwen 和 Musci 模型卡均列 Apache 2.0。現有 Windows 完整包和 Docker 已依賴 sherpa-onnx，但鎖定版本各自不同，可先用相應平台的既有版本確認 Zipformer 所需功能，再決定升版或單獨打包。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [Musci 模型卡](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019) · [完整 GGUF 載入](../zh-TW/qwen-gguf-override.md) · [Windows 依賴](../../requirements/windows-build.lock) · [Docker 依賴](../../requirements/server-docker.txt)

## 建議的模組責任

```mermaid
flowchart TB
    accTitle: 建議的 CapsWriter 辨識流程
    accDescr: 桌面和檔案入口共用工作排程，轉接器交給推論執行環境，定稿由 CapsWriter 格式化和派送。
    desktop["桌面快捷鍵與收音"] --> ws["CapsWriter WebSocket"]
    files["Web、CLI、TUI 或 SDK"] --> http["CapsWriter HTTP"]
    ws --> work["錄音會話、檔案工作與有界排程"]
    http --> work
    work --> adapters["推論轉接器"]
    adapters --> runtime["模型、裝置與原生推論"]
    runtime -->|辨識結果| adapters
    adapters -->|暫定文字或定稿| work
    work -->|暫定文字| preview["用戶端預覽"]
    work -->|定稿| format["文字格式、字幕與結果派送"]
    format --> output["原視窗輸出或檔案回應"]
```

1. **桌面錄音與輸出。** 沿用快捷鍵、裝置選擇、原視窗檢查及可複製的逐字稿。用戶端可以呈現麥克風、連線與模型冷暖狀態。暫定文字採整份替換，定稿才觸發熱詞後處理、選用 LLM 角色和文字注入。由鬆鍵決定結束，先送齊尾端音訊再提交。VAD 可協助預覽或分段，句首與句尾完整度由實測決定是否啟用。[桌面錄音](../../core/client/audio/recorder.py) · [結果輸出](../../core/client/output/result_processor.py) · [V3 錄音需求](../zh-TW/v3-readiness.md)
2. **CapsWriter Server 會話與檔案工作。** 沿用 HTTP、WebSocket 對外契約及結果路由。由 CapsWriter 決定連線身分、期限、取消、資源上限與結果派送。以 `(socket_id, task_id)` 隔離會話。串流轉接器接收依序、去除分段重疊的 PCM，每個會話只開一個 stream，完成後排空剩餘音訊並產生一份終止結果。離線轉接器仍可走現有切片、重疊合併。斷線或取消會釋放會話並丟棄晚到結果，個別後端若無法立即中止推論，使用有界清理及既有程序監督策略。[訊息契約](../../core/protocol.py) · [排程](../../core/server/worker/task_handler.py) · [HTTP 路由](../../fork_server/http_api/task_router.py)
3. **推論轉接器與執行環境。** 第一階段沿用 `BaseASREngine` 的分段介面，重用既有 CrispASR 轉接器。到首個有狀態後端時，再加入一個辨識會話介面，提供餵 PCM、完成和取消。內部統一 16 kHz 單聲道 PCM 及相對原音訊的時間。把子程序啟停、協定、裝置確認及模型格式留在轉接器，讓核心只讀當次實際能力，例如偏置方式、預覽種類、最大音訊長度和時間碼來源。管理式本機子程序是第一種部署，現有 CapsWriter 遠端部署能直接服務桌面。日後確有獨立 GPU 主機或共享管理需求，再接私有外部推論服務。[引擎契約](../../core/server/engines/base.py) · [現有原生子程序](../../core/server/engines/qwen_full_gguf.py)
4. **文字與字幕。** 語言提示、推論時熱詞偏置、桌面音素／規則校正分別驗證。標點模型、強制對齊和 ASR 可交給對應推論執行環境，由 CapsWriter 決定何時呼叫。保留文字格式、繁體偏好、字幕輸出及隱私選項的既有語意，統計時區分模型原生、強制對齊與估算時間碼。轉接器的日誌及暫存也要遵守工作隱私設定。[文字格式](../../core/server/formatter/text_formatter.py) · [時間碼與 HTTP 隱私](../zh-TW/openai-api.md)

## 試驗順序與採用條件

| 次序 | 做法 | 通過條件 |
| --- | --- | --- |
| **1. 建立定稿對照** | 在現有 fork-owned 設定路徑選用 CrispASR，與已發布的分離式 Qwen、Fun-ASR-Nano 對照。第一輪固定同一批音訊、硬體、語言及後處理。如有位元相同且雙方相容的權重，直接比較執行環境。格式不同時固定原始 checkpoint，分別記錄轉檔與量化，將結果解讀為整條路徑的差異。 | WebSocket、HTTP、字幕格式、context、熱詞、模型閒置與回復都可獨立比較。固定 runtime／權重雜湊後，在離線環境完成一次冷啟到定稿。候選以選用設定部署，現有路徑可透過設定回復。 |
| **2. 驗證即時聽寫** | 在 Windows x64 CPU 做三組並排比較，使用現有定稿、Zipformer 單路、Zipformer 預覽加現有定稿。暖機和喚醒分開，同步測一筆長檔上傳對短聽寫的影響。 | 預覽必須出現在鬆鍵前且穩定到可閱讀。用相同錄音測中英混說、頭尾與熱詞。壓力和故障測試涵蓋取消後重錄、佇列塞滿、程序退出、短尾段及目標視窗改變。每筆只送出一次定稿，競態下仍可穩定取回已產生的逐字稿。 |
| **3. 收斂預設與包裝** | `audio.cpp` 加入 GPU／對齊對照，`speech.cpp` 加入 Realtime／Vulkan 對照。只將驗收通過的組合列入對應平台的支援清單，保留舊部署設定的回復路徑。 | 在 Windows CPU、實際 Linux NVIDIA、Tesla P4 各記錄適用候選的依賴、實際裝置、冷暖延遲、記憶體峰值及失敗率。單一路徑通過即可發布。雙模型需證明預覽收益足以支撐額外資源和部署複雜度。 |

**量測方式。** 延用 `scripts.benchmark_asr` 的同稿比較來測 HTTP，若原生後端缺少 `verbose_json`，從 CapsWriter 相容介面比較。桌面另用同一個本機單調時鐘記錄按鍵、第一個可讀且持續穩定的預覽、鬆鍵、尾段送完、定稿抵達及文字送出。回報 p50/p95、預覽改寫幅度、CER/WER/MER、實際繁體文字差異、熱詞誤觸、無聲誤辨、頭尾漏音及字幕時間偏差。先逐平台建立基線，再採用能降低暖機後鬆鍵至上屏等待、且維持品質和相容性的方案。上游長檔即時率留作容量參考。下一個實作切片宜是 **CrispASR 定稿對照 + 桌面各階段延遲量測**，有了基線再衡量 Zipformer 預覽是否值得。[評測工具](../../scripts/benchmark_asr.py) · [資料集與計分](../zh-TW/asr-benchmark.md) · [既有驗收情境](../zh-TW/v3-readiness.md#效能)
