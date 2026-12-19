# 在 CapsWriter v4 使用 Cohere Transcribe 2

[English](../en/cohere-transcribe-2.md) · [效能實測](../V4.md) · [從 v3 遷移](migration-v3-to-v4.md)

Windows 客戶端可直接連線至 Linux x86-64 Docker Server。模型在伺服器本機執行，無須 Cohere API 金鑰。Windows 與 Intel Mac 原生伺服器保留原有模型選項。

| `CAPSWRITER_MODEL_TYPE` | 預設 Q8_0 權重 | 來源 |
| --- | ---: | --- |
| `cohere-transcribe-2.0` | 2.31 GB | [Cohere 標準版](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF) |
| `cohere-transcribe-2.0-nano` | 504 MB | [Cohere Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) · [GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) |

## 啟動與切換

1. 備份 Compose、`.env`、設定、模型卷與自備權重。每個模型卷只保留一套受管權重，切換時先移除舊權重。要並行比較請使用獨立專案、連接埠與模型卷。切換前請先備妥網路或完整的離線卷。
2. 使用包含此功能的 v4 映像。從 v4 分支試跑可執行 `docker build -f docker/server/Dockerfile -t capswriter-server:v4-local .`，並在 `.env` 寫入 `CAPSWRITER_SERVER_IMAGE=capswriter-server:v4-local`。保留既有 HTTP 金鑰及其餘設定，加入下列值。

```dotenv
CAPSWRITER_MODEL_TYPE=cohere-transcribe-2.0
CAPSWRITER_COHERE_QUANTIZATION=q8_0
CAPSWRITER_COHERE_FINAL_SECONDS=15
CAPSWRITER_COHERE_BACKEND=cpu
CAPSWRITER_COHERE_TRANSCRIPT_MODE=verbatim
CAPSWRITER_NUM_THREADS=4
```

3. NVIDIA 主機可啟用 Compose 的 NVIDIA 區塊，設 `CAPSWRITER_INFERENCE_HARDWARE=gpu` 和 `CAPSWRITER_COHERE_BACKEND=cuda`。CUDA 初始化失敗會報錯。要改用 CPU，請明確改回 `cpu`。Qwen 的權重來源、SHA-256、溫度及後端設定不影響 Cohere。
4. 執行 `docker compose up -d capswriter-server`。首次啟動下載指定權重及 [CrispASR v0.8.60](https://github.com/CrispStrobe/CrispASR/releases/tag/v0.8.60)，核對大小和 SHA-256。離線部署可先在同架構、同 CPU 指令集及相同後端的連網主機啟動，停止後複製整個模型卷及相同映像。若使用 Web 設定管理，請明確設定 `CAPSWRITER_MODEL_TYPE=` 並重建容器，之後從「辨識模型」選擇、儲存並重啟。
5. [分離部署](../inference-service.md) 請以 `docker compose -f compose.inference.yml up -d --build` 同步兩個服務。此模式的 HTTP 模型清單只提供 `whisper-1`。

## 標準版量化與預覽定稿

選定標準版後，只需改 `.env` 的 `CAPSWRITER_COHERE_QUANTIZATION`，再執行 `docker compose up -d capswriter-server`。單純 `restart` 不會重新讀取 `.env`。模型名稱與客戶端設定維持不變。大小寫皆可，也接受 `q8`、`q6k`、`q4k`。[三種量化的實測比較](../reports/experiments/cohere-quant-20261218/README.md)

| 參數值 | 下載量 | 建議 |
| --- | ---: | --- |
| `q8_0`（預設） | 2.31 GB | 顯存充足，優先考慮辨識品質 |
| `q6_k` | 1.80 GB | 希望較 Q8_0 少用約 490 MiB 顯存 |
| `q4_k` | 1.25 GB | 顯存有限或 CPU 部署 |

每個模型卷只保留一份受管 ASR 權重。容器啟動時核對所選權重的大小與 SHA-256，檔案有效就離線沿用。切換時先清除舊受管權重再下載。若下載失敗，舊版不會自動復原，請恢復網路後重試，或還原備份卷。設定無效會在清除前報錯。執行檔、使用者自備的匯入檔與外部備份另計。用 `docker compose logs capswriter-server` 確認實際的 `cohere-transcribe-2-*.gguf` 檔名。分離部署請查看 `capswriter-inferencer` 日誌。

`CAPSWRITER_COHERE_FINAL_SECONDS` 設定放開按鍵後整句重辨的上限，可填 0 到 64 的整數。設為 0 時仍可看預覽，定稿採分段拼接。錄音超過上限也會拼接，不會截短。此設定不改變預覽間隔或 HTTP 檔案轉錄。

預設 15 秒是為了控制重算時間與記憶體，每個連線最多多保留 960,000 位元組的音訊。若常說 20 到 30 秒，可試設 `30`，上限增至 1,920,000 位元組。64 秒是伺服器單次推論任務上限，CrispASR 仍可能在內部切段。只改秒數不必重新下載有效權重。

## 驗收

啟用 HTTP API 後，檢查 `/ready` 的 `model` 和認證後的 `/v1/models`。以下範例假設 shell 已設定 HTTP 金鑰，且單服務已選標準版。

```sh
curl --fail-with-body http://127.0.0.1:6017/v1/audio/transcriptions \
  -H "Authorization: Bearer $CAPSWRITER_HTTP_API_KEY" \
  -F file=@sample.wav -F model=cohere-transcribe-2.0 -F language=zh \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

- `whisper-1` 與目前的 Cohere 名稱走相同分段流程，保留標點及逐詞起始時間。缺少完整逐詞對齊的片段仍保留文字，起始時間依該片段長度均分估算。這些片段的字幕時間可能有偏差，重疊處的文字若無法匹配，可能出現重複。請求無法切換已載入的模型。整檔字幕或雙聲道講者標記請用 `capswriter-crispasr`。獨立長檔行程會再載入一份權重。
- 支援 `auto`、`ar de el en es fr it ja ko nl pl pt vi zh`。自動模式無法回報偵測出的語言。中文可填 `zh-TW`，需要繁體輸出時開啟客戶端繁體轉換。`verbatim` 保留語助詞與重複，`clean` 請模型整理，實際差異依錄音而定。HTTP 請留空 `prompt`，省略 `temperature` 或設為零。WebSocket 的 Qwen 上下文不會套用。
- Windows 開啟即時聽寫預覽後試講。WebSocket 邊收音邊按片段回傳，麥克風略過逐詞對齊。標準版在重辨上限內以整句結果取代預覽。放開按鍵後需要多等一次推論，CPU 若有積壓建議關閉預覽。HTTP 上傳完成後才回傳結果，`stream=true` 仍不支援。

## 回退

恢復原本的 `CAPSWRITER_MODEL_TYPE`、映像和硬體設定，使用 Web 管理時也還原儲存的模型。Musci 使用 `qwen_asr` 搭配原 `CAPSWRITER_QWEN_GGUF_SOURCE`，沿用 CrispASR v0.8.55。還原備份模型卷或允許重新下載，重建服務，再驗證短句。HTTP 用戶端改回 `whisper-1` 即可跨模型使用。
