# OpenAI-Compatible ASR HTTP API

CapsWriter-Offline 在 WebSocket 服務之外，可選擇性提供與 [OpenAI Whisper Audio API](https://platform.openai.com/docs/api-reference/audio) 同形的 HTTP 端點。任何使用 OpenAI SDK 的程式只要把 `base_url` 指向本服務，即可零修改改用本地離線識別。

WebSocket 與 HTTP 預設共用辨識行程。使用完整 CrispASR GGUF 時，可為原生長檔另啟 Musci 行程。

---

## 1. 啟用

預設**關閉**。透過環境變數啟用：

| 變數 | 預設 | 說明 |
|---|---|---|
| `CAPSWRITER_HTTP_API_ENABLE` | `false` | `true` 啟用 HTTP API |
| `CAPSWRITER_HTTP_API_BIND` | `127.0.0.1` | 監聽位址；對外請改 `0.0.0.0` 並一定要設 `KEY` |
| `CAPSWRITER_HTTP_API_PORT` | `6017` | 監聽 port（與 WebSocket port 不同） |
| `CAPSWRITER_HTTP_API_KEY` | _(空)_ | Bearer token；空字串視為不啟用認證 |
| `CAPSWRITER_HTTP_API_KEY_FILE` | _(空)_ | 伺服器端 Bearer token 檔案；適合 Docker secrets / service manager，明確 `KEY` 優先 |
| `CAPSWRITER_HTTP_API_ALLOW_INSECURE_BIND` | `false` | 允許非 loopback bind 在無 KEY 下啟動；只適合受信任測試網路 |
| `CAPSWRITER_HTTP_API_MAX_UPLOAD_MB` | `100` | 單次上傳上限（MB） |
| `CAPSWRITER_HTTP_API_TASK_TIMEOUT` | `600` | 單次轉錄超時（秒）；ffmpeg 解碼與等待識別共用 |
| `CAPSWRITER_HTTP_API_MAX_CONCURRENT_REQUESTS` | `2` | 同時允許進入上傳/解碼/等待識別的 HTTP 轉錄請求數 |
| `CAPSWRITER_CRISPASR_ISOLATE_LONG_FILES` | `false` | 完整 GGUF 模式下為原生長檔另啟 Musci 行程。此行程於第一筆長檔載入，需額外 RAM 或 VRAM。 |
| `CAPSWRITER_SERVER_MAX_WEBSOCKET_CONNECTIONS` | `8` | 同時 admitted 的 WebSocket client 上限；超額以 `1013` 拒絕 |
| `CAPSWRITER_SERVER_MAX_WEBSOCKET_TASK_SECONDS` | `3600` | 單一 WebSocket task 的累計音訊秒數上限；超出時只終止該 composite stream |
| `CAPSWRITER_HTTP_API_CORS_ORIGINS` | _(空)_ | 逗號分隔的瀏覽器 origin allowlist；空字串表示不加 CORS middleware |
| `CAPSWRITER_HTTP_API_LOG_TRANSCRIPTS` | `false` | 預設不把 prompt/context 或轉錄文字寫入 server log/console；設 `true` 才保留全文診斷輸出 |

HTTP API env 會在 server 啟動時驗證；明確設定的無效值會讓啟動失敗，而不是靜默退回預設值。
當 `CAPSWRITER_HTTP_API_ENABLE=true` 且 `BIND` 不是 loopback（例如 `0.0.0.0`、`::`、LAN IP 或 hostname）時，必須設定 `CAPSWRITER_HTTP_API_KEY` 或 `CAPSWRITER_HTTP_API_KEY_FILE`；若確定只在受信任測試網路使用，才可設 `CAPSWRITER_HTTP_API_ALLOW_INSECURE_BIND=true` 明確覆寫。

| 變數 | 驗證規則 |
|---|---|
| `CAPSWRITER_HTTP_API_ENABLE` | `true/false`、`yes/no`、`on/off`、`1/0` |
| `CAPSWRITER_HTTP_API_PORT` | `1..65535` |
| `CAPSWRITER_HTTP_API_KEY_FILE` | UTF-8 檔案必須可讀且內容去除空白後不可為空 |
| `CAPSWRITER_HTTP_API_ALLOW_INSECURE_BIND` | `true/false`、`yes/no`、`on/off`、`1/0` |
| `CAPSWRITER_HTTP_API_LOG_TRANSCRIPTS` | `true/false`、`yes/no`、`on/off`、`1/0` |
| `CAPSWRITER_HTTP_API_MAX_UPLOAD_MB` | `>= 1` |
| `CAPSWRITER_HTTP_API_TASK_TIMEOUT` | `>= 1` 秒 |
| `CAPSWRITER_HTTP_API_MAX_CONCURRENT_REQUESTS` | `>= 1` |
| `CAPSWRITER_SERVER_MAX_WEBSOCKET_CONNECTIONS` | `1..1024` |
| `CAPSWRITER_SERVER_MAX_WEBSOCKET_TASK_SECONDS` | `1..86400` 秒 |
| `CAPSWRITER_HTTP_API_CORS_ORIGINS` | `http://` 或 `https://` origin，不含 path/query；`*` 允許但只建議本機測試 |

### 1.1 Docker

唯一 [`docker-compose.yml`](../docker-compose.yml) 已提供 HTTP mapping，預設 loopback。
在 `.env` 啟用 API 並設定 key 後重建；下方只是相關欄位示意，不需再加入重複的 port：

```yaml
environment:
  CAPSWRITER_HTTP_API_ENABLE: "true"
  CAPSWRITER_HTTP_API_BIND: 0.0.0.0
  CAPSWRITER_HTTP_API_PORT: "6017"
  CAPSWRITER_HTTP_API_KEY: "${CAPSWRITER_HTTP_API_KEY}"  # 由 host 環境注入
  # 或用 secret file:
  # CAPSWRITER_HTTP_API_KEY_FILE: "/run/secrets/capswriter-http.key"
  CAPSWRITER_HTTP_API_CORS_ORIGINS: "http://127.0.0.1:5173"
ports:
  - "127.0.0.1:6017:6017"
```

Docker 內的 HTTP API 可維持 `CAPSWRITER_HTTP_API_BIND=0.0.0.0`，讓 Docker port publishing 連得到容器服務；host 端是否對 LAN 開放由 `ports` 的 host IP 控制。本 repo 的 Compose 預設使用 `CAPSWRITER_HTTP_API_PUBLISH_HOST=127.0.0.1`。只有要 LAN 共享時才把 publish host 改成 `0.0.0.0`，並同時設定 KEY 與防火牆。

```bash
docker compose up -d --force-recreate capswriter-server
docker compose logs -f capswriter-server | grep "HTTP API 監聽"
```

### 1.2 裸機

```bash
export CAPSWRITER_HTTP_API_ENABLE=true
python start_server_docker.py
```

啟動成功後 log 出現：

```
HTTP API 監聽 127.0.0.1:6017 (auth=off)
```

---

## 2. 端點

### 2.1 `POST /v1/audio/transcriptions`

OpenAI Whisper 規格的 multipart 端點。

**Form fields**：

| 欄位 | 必填 | 預設 | 說明 |
|---|---|---|---|
| `file` | ✅ | — | 音訊檔；ffmpeg 能解的格式都行（mp3/wav/m4a/flac/ogg/webm/...） |
| `model` | 是 | — | `whisper-1` 走相容轉錄。完整 CrispASR GGUF 模式也接受 `capswriter-crispasr`，直接執行整檔轉錄。 |
| `language` | — | `auto` | 語言提示；接受 `chinese`/`english` 等統一名稱，也接受常見 OpenAI-style alias 如 `zh`、`en`、`ja`、`ko`；最長 32 字元，只允許英數與 `-`（`_` 會轉成 `-`） |
| `prompt` | — | _(無)_ | 轉為 upstream `Task.context` 傳給 recognizer；會正規化換行並截斷到前 2048 字元 |
| `response_format` | — | `json` | `json`、`text`、`verbose_json`、`srt` 或 `vtt`。`capswriter-crispasr` 另接受 `diarized_json`，左右聲道內容相同時回 `400`。 |
| `temperature` | — | `0.0` | `whisper-1` 使用相容欄位。`capswriter-crispasr` 把提供的值交給原生推論。省略時沿用伺服器設定。 |

上傳和音訊時長超限會回 `413`。原生長檔從 multipart 暫存檔逐段解碼至 WAV，工作完成、取消或逾時後清理。`diarized_json` 使用聲道區分講者。單聲道及同軌雙聲道可改用其他輸出格式。

**Headers**：

```
Authorization: Bearer <CAPSWRITER_HTTP_API_KEY>   # 僅在伺服器有設 KEY 時需要
```

**回應**：

| `response_format` | Content-Type | 範例 |
|---|---|---|
| `json` | `application/json` | `{"text": "你好世界"}` |
| `text` | `text/plain; charset=utf-8` | `你好世界` |
| `srt` | `application/x-subrip; charset=utf-8` | 標準 SRT |
| `vtt` | `text/vtt; charset=utf-8` | 標準 WebVTT |
| `verbose_json` | `application/json` | 含 `duration` / `segments` / `words` |

成功回應會帶 `X-CapsWriter-Task-ID` header，方便把客戶端請求對回 server log。

`verbose_json` 範例：

```json
{
  "task": "transcribe",
  "language": "auto",
  "duration": 3.21,
  "text": "你好世界",
  "segments": [
    {"id": 0, "seek": 0, "start": 0.0, "end": 3.21, "text": "你好世界"}
  ],
  "words": [
    {"word": "你", "start": 0.10, "end": 0.32},
    {"word": "好", "start": 0.32, "end": 0.55}
  ]
}
```

`verbose_json.language` 不是 detected-language metadata。有傳入 hint 時回正規化後的
hint；未傳時固定為本機 sentinel `"auto"`，因為目前共用 `Result` 沒有可靠且跨
backend 一致的 detected-language 欄位。

**錯誤回應**：

非 `/ready` 端點的 HTTP error 會使用 OpenAI-style JSON envelope，方便 SDK / proxy / Web client 統一處理：

```json
{
  "error": {
    "message": "Missing or invalid Authorization header",
    "type": "authentication_error",
    "param": null,
    "code": null
  }
}
```

| Status | 觸發條件 |
|---|---|
| `400` | 空檔案、檔案無法解碼、音訊過短（< 0.05s） |
| `401` | 已設 `KEY` 但 `Authorization` header 缺失或 token 錯誤 |
| `413` | 上傳超過 `MAX_UPLOAD_MB` |
| `422` | multipart/form 欄位缺失或型別錯誤 |
| `500` | 找不到 `ffmpeg`、識別子進程異常 |
| `501` | `/v1/audio/translations` 明確未實作 |
| `503` | recognizer 不可用或已進入 fail-stop；等待 supervisor 重啟 |
| `504` | 任務超過 `TASK_TIMEOUT` |

### 2.2 `POST /v1/audio/translations`

明確回傳 `501 Not Implemented`。CapsWriter 本地模型不做語種翻譯。若伺服器啟用 Bearer auth，此端點仍會先驗證 `Authorization` header，未授權請求回 `401` 而不是 `501`。

### 2.3 `GET /health`

```json
{"status": "ok", "model": "qwen_asr", "version": "2.5"}
```

### 2.4 `GET /ready`

部署用 readiness/diagnostic endpoint。它不需要 API key，也不暴露 token；用來確認 HTTP sidecar 已綁定 `task_router`、recognizer child 仍存活，且系統可找到 `ffmpeg`。

Ready 時回 `200`：

```json
{
  "status": "ok",
  "model": "qwen_asr",
  "version": "2.6",
  "checks": {
    "task_router_bound": true,
    "recognizer_process_alive": true,
    "ffmpeg_available": true
  },
  "config": {
    "auth_enabled": true,
    "max_upload_mb": 100,
    "max_audio_seconds": 3600.0,
    "task_timeout": 600.0,
    "max_concurrent_requests": 2,
    "max_pending_requests": 4,
    "cors_enabled": true,
    "cors_origins_count": 2,
    "log_transcripts": false
  }
}
```

若必要檢查失敗，回 `503` 且 `status="degraded"`。

### 2.5 `GET /v1/models`

回應至少包含 `whisper-1`。實際推論引擎由 `CAPSWRITER_MODEL_TYPE` 決定。完整 CrispASR GGUF 模式另列出 `capswriter-crispasr`。

使用 [Cohere Transcribe 2](zh-TW/cohere-transcribe-2.md) 時，單服務另列出當前的 `cohere-transcribe-2.0` 或 `cohere-transcribe-2.0-nano`，兩者都走與 `whisper-1` 相同的分段路徑。指定未載入的版本會回 HTTP 400。分離部署僅提供 `whisper-1`。Cohere 各路徑均要求空白 `prompt` 和零或省略的 `temperature`。要取得逐詞時間戳，使用分段路徑搭配 `response_format=verbose_json` 及 `timestamp_granularities[]=word`。

```json
{"object": "list", "data": [{
  "id": "whisper-1", "object": "model",
  "owned_by": "capswriter-offline", "created": 0
}]}
```

---

## 3. 整合範例

### 3.1 OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:6017/v1",
    api_key="dummy",
)

with open("meeting.mp3", "rb") as f:
    r = client.audio.transcriptions.create(
        model="whisper-1",
        file=f,
        response_format="verbose_json",
    )

print(r.text)
for seg in r.segments:
    print(f"[{seg.start:.2f}-{seg.end:.2f}] {seg.text}")
```

### 3.2 curl

```bash
# 最小：拿 text
curl -X POST http://localhost:6017/v1/audio/transcriptions \
  -F file=@meeting.mp3 \
  -F model=whisper-1 \
  -F response_format=text

# verbose JSON + 認證
export CAPSWRITER_HTTP_API_KEY="$(< /secure/path/capswriter-http.key)"
curl -X POST https://your-host:6017/v1/audio/transcriptions \
  -H "Authorization: Bearer ${CAPSWRITER_HTTP_API_KEY}" \
  -F file=@meeting.mp3 \
  -F model=whisper-1 \
  -F response_format=verbose_json
```

模型已載入後，可用診斷工具同時檢查 health、models 與三種轉錄格式。若有已知內容的測試音訊，加入 `--expect` 讓檢查失敗於錯誤轉錄：

```bash
python check_http_api.py \
  --host 127.0.0.1 \
  --port 6017 \
  --audio /path/to/known-speech.wav \
  --expect "expected transcript text" \
  --timeout 600
```

If auth is enabled, the diagnostic client can pass `--key-file /run/secrets/capswriter-http.key` or set `CAPSWRITER_HTTP_API_KEY_FILE` so the client-side token is read from a non-empty UTF-8 file instead of being placed directly in the shell command.

The diagnostic client streams multipart uploads and caps each live HTTP response body before JSON parsing or error preview output, so a misrouted proxy or broken server cannot make the release check consume unbounded memory.

### 3.3 Node / TypeScript

```ts
import OpenAI from "openai";
import fs from "fs";

const client = new OpenAI({
  baseURL: "http://localhost:6017/v1",
  apiKey: "dummy",
});

const r = await client.audio.transcriptions.create({
  model: "whisper-1",
  file: fs.createReadStream("meeting.mp3"),
  response_format: "srt",
});
console.log(r);
```

---

## 4. 架構

```
┌────────────┐  HTTP POST    ┌────────────────────────────────┐
│ OpenAI SDK │ ────────────► │ FastAPI ([fork_server/http_api│
└────────────┘               │   /api.py](../fork_server/http_│
                             │   api/api.py))                  │
                             │  ├─ ffmpeg → PCM                │
                             │  ├─ task_router.register        │
                             │  └─ split & enqueue Task        │
┌────────────┐  WebSocket    │           │                     │
│  WS client │ ────────────► │  ws_recv  ▼                     │
└────────────┘               │     ┌──────────┐                │
                             │     │ queue_in │                │
                             │     └────┬─────┘                │
                             │          ▼                      │
                             │  ┌─────────────────┐            │
                             │  │ recognizer 子   │            │
                             │  │ 进程（單一）    │            │
                             │  └────┬────────────┘            │
                             │       ▼                         │
                             │     ┌──────────┐                │
                             │     │queue_out │                │
                             │     └────┬─────┘                │
                             │          ▼                      │
                             │  [fork_server/http_api/         │
                             │   ws_send_with_http.py]         │
                             │   ├─ try_resolve(HTTP future)   │
                             │   └─ WebSocket targeted dispatch│
                             └─────────────────────────────────┘
```

### 4.1 共用 recognizer

WebSocket 與 HTTP 預設使用同一個辨識行程和 `state.queue_in`。開啟 `CAPSWRITER_CRISPASR_ISOLATE_LONG_FILES` 時，`capswriter-crispasr` 每次接受一筆原生長檔到另一個 CrispASR 行程。該行程在第一筆請求載入，重疊的原生請求回 `429`。預設兩個 HTTP 併發名額可讓一筆 `whisper-1` 與原生長檔並行。取消原生請求會回收其行程，由下一筆原生請求重新載入。

### 4.2 結果回流

[`fork_server/http_api/ws_send_with_http.py`](../fork_server/http_api/ws_send_with_http.py) 從 `state.queue_out` 拉結果時：

1. 先讓 `task_router.try_resolve(result)` 攔截 HTTP 任務（pending 任務的中間/最終結果都會被吸收；已取消或 timeout 的 HTTP 任務會用 bounded tombstone 吸收晚到結果）。
2. 若不是 HTTP 任務，走原本的 WebSocket 派發路徑（與上游 `core/server/connection/ws_send.py` 邏輯相同）。

### 4.3 合成 socket_id

HTTP 任務使用合成 `socket_id="http:<task_id>"` 並加入 `state.sockets_id`（跨進程 `Manager().list()`）。recognizer 子進程的 TaskHandler 檢查 `task.socket_id not in sockets_id` 來判定上游是否還在；合成的 socket_id 滿足這個檢查，讓 HTTP 任務不會被丟棄。

HTTP request 成功、timeout、server error、upload 後斷線或客戶端取消時，都會清理 pending future 與合成 socket id；result 與 disconnect 同時完成時 result 優先，disconnect watcher 一定會回收。尚未開始的 Task 也會在 worker ingress 與推論前各做一次 socket/deadline recheck。Recognizer startup model load 受 `CAPSWRITER_SERVER_MODEL_LOAD_TIMEOUT`（預設 600 秒）限制，超時會先 terminate/kill/reap child 再讓啟動失敗。Parent 另監看同步 inference lease：HTTP deadline 加兩秒 grace 仍未返回，或任何 call 超過 `CAPSWRITER_SERVER_WORKER_STALL_TIMEOUT`（預設 900 秒），會 bounded terminate/kill child 並讓整個 server fail-stop。由 supervisor 重啟整個服務；不 hot-restart shared worker，以免破壞 worker 內 desktop/WebSocket session。

### 4.4 並發

- **識別嚴格串行**：recognizer 一次處理一個 Task，多個 HTTP 請求 = 自然 FIFO backpressure。
- **跨 process staging 有硬上限**：`queue_in` 最多 8 個 Task，worker 公平 buffer 另最多 8 個；每段最長 64 秒 float32／16 kHz／mono PCM，恰為 4,096,000 bytes。HTTP/WS producer 都等待容量，WS 以 non-blocking put cooperative retry，不會阻塞 asyncio loop；單一 admitted WS frame 最多 6 MiB且只預取一個 message，預設同時最多 8 個 admitted connection。單一 WS task 預設最多累計 3,600 秒音訊；超限會回 final `websocket_task_audio_limit_exceeded`，並只清除該 `(socket_id, task_id)` cache／worker session。
- **結果派發有硬上限**：`queue_out` 最多 8 筆；每個 WebSocket peer 只有一個 active send 與最多 8 個依 task 排序的 pending snapshot。同 task intermediate 可 coalesce，不同 task final 會保留；send 超過五秒或 overflow 只隔離該 peer，不會阻塞 HTTP result 或其他 client。
- **HTTP 請求有上限**：`CAPSWRITER_HTTP_API_MAX_CONCURRENT_REQUESTS` 限制同時進入上傳、解碼與等待識別的 request 數，避免大量請求同時佔用記憶體與 ffmpeg subprocess。
- **解碼/格式化並行**：ffmpeg 解碼與 OpenAI 格式化在 asyncio loop 內可重疊。
- **聽寫與長檔並行**可用上文的獨立 Musci 行程。多筆長檔同時推論則需橫向擴充。

預設兩個 active HTTP request 的 upload 與 decoded PCM 額度為
`2 × (104,857,600 + 230,400,000) = 670,515,200` bytes。再計入 8 格 input queue、
8 格 worker buffer、一個 active worker segment，以及兩個 HTTP producer 各自可能
blocked 的一段，保守 logical HTTP audio-payload ceiling 恰為 `748,339,200` bytes
（713.671875 MiB）。這不含模型、allocator、ffmpeg working memory、序列化瞬間 copy，
也不含依連線個別有界的 WebSocket frame/cache。該預算描述 `whisper-1` 分段路徑。原生長檔以暫存磁碟保存上傳和 PCM，CrispASR 行程另有推論記憶體用量。

CapsWriter 讀取本機 CrispASR 回應時，模型查詢與分段辨識每次最多 1 MiB。`capswriter-crispasr` 一次回傳整份逐字稿、字幕或 JSON，上限為 16 MiB。這是解析前的回應大小，解析 JSON 與跨行程傳遞結果還需要額外記憶體。超限會拒絕整筆結果，請分割長檔後重試。

---

## 5. 推薦的模型搭配

HTTP API 偏 batch/互動式場景，推薦切到 `fun_asr_nano` 降延遲：

```bash
CAPSWRITER_HTTP_API_ENABLE=true \
CAPSWRITER_MODEL_TYPE=fun_asr_nano docker compose \
  up -d --force-recreate
```

| 模型 | 平均單次延遲（5s 音訊） | 適用 |
|---|---|---|
| `qwen_asr`（預設） | ~2-4s | 高精度長段轉錄、字幕 |
| `fun_asr_nano` | ~0.5-1.5s | 互動聊天、whisper SDK 即時呼叫 |

切換時客戶端**不需要重啟**，只需重啟 server。

---

## 6. 安全建議

| 場景 | 建議 |
|---|---|
| 僅本機用 | 裸機預設 `BIND=127.0.0.1` 可無 KEY；Docker Compose 預設 publish host 是 `127.0.0.1`，但若 HTTP API 以容器內 `BIND=0.0.0.0` 啟用仍需設 KEY |
| 同 LAN 共享 | 設 `KEY`、`BIND=0.0.0.0`、publish host `0.0.0.0`、防火牆限制來源 IP |
| 對外公網 | 設 `KEY`、reverse proxy 加 TLS、限制 IP、設低 `MAX_UPLOAD_MB` 與 `TASK_TIMEOUT` |

KEY 為純 Bearer token，比對時使用 constant-time compare；header 必須剛好是 `Bearer <token>` 兩段，`Bearer` scheme 大小寫不敏感。建議使用 ≥ 32 字元隨機字串：

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

HTTP API 預設只記錄 task id、時延、音訊大小、格式、語言與文字長度，不記錄 prompt/context 或轉錄內容。若需要在單人本機 debug 時看全文，才設定 `CAPSWRITER_HTTP_API_LOG_TRANSCRIPTS=true`；共享主機、LAN 或公網部署請維持預設 `false`。

---

## 7. 已知限制

| 限制 | 原因 | 影響 |
|---|---|---|
| `whisper-1` 的 `temperature` 為相容欄位 | sampling 依伺服器辨識設定而定 | 需要逐次調整時可在完整 GGUF 模式使用 `capswriter-crispasr` |
| 語言提示依 backend 支援度生效 | Qwen3-ASR 與 Fun-ASR-Nano 的支援語言不同 | 不支援的語言會落回該 backend 的預設行為 |
| 無 streaming（SSE） | OpenAI Whisper API 本身亦無 streaming | 需 streaming 請用 WebSocket |
| `/v1/audio/translations` 永不實作 | 本地模型不做翻譯 | 客戶端如用 `translate()`，請改 `transcribe()` |

---

## 8. 故障排除

| Symptom | 原因 / 解法 |
|---|---|
| 啟動時 `CAPSWRITER_HTTP_API_KEY or CAPSWRITER_HTTP_API_KEY_FILE is required...BIND is not loopback` | HTTP API 啟用且 bind 到非 loopback；設定 `CAPSWRITER_HTTP_API_KEY` 或 `CAPSWRITER_HTTP_API_KEY_FILE`，或只在受信任測試網路設 `CAPSWRITER_HTTP_API_ALLOW_INSECURE_BIND=true` |
| 啟動時 `CAPSWRITER_HTTP_API_KEY_FILE could not be read` | key file 路徑不存在或 container/service 沒有讀取權限；確認 secret mount 與檔案權限 |
| 啟動時 `HTTP API 已啟用但系統找不到 ffmpeg` | Docker image 應已內建；裸機請 `apt install ffmpeg` |
| `500 Server misconfigured: ffmpeg not found` | 同上 |
| `400 Audio decode failed` | 不是音訊檔、編碼損壞，或 ffmpeg 解碼超過 `TASK_TIMEOUT`；timeout 會 kill ffmpeg 並以 bounded cleanup 等待退出，錯誤內容會截斷避免巨大 response/log，本機可用 `ffmpeg -i <file>` 看完整細節 |
| `503 /ready degraded` | `ffmpeg` 不在 PATH 或 HTTP router 尚未綁定；看 `checks` 欄位 |
| `504 Recognition timeout` | 已完成解碼但 recognizer 等待超過 `TASK_TIMEOUT`；對長音訊調高 timeout，對 CPU 部署考慮 `fun_asr_nano` 或啟用 GPU |
| `413 File too large` | 調高 `MAX_UPLOAD_MB` 或客戶端側分片 |
| `401 Missing or invalid Authorization` | header 必須是 `Bearer <token>` 格式（scheme 大小寫不敏感）；token 對應 `CAPSWRITER_HTTP_API_KEY` |

---

## 9. 程式檔案地圖

| 檔案 | 職責 |
|---|---|
| [`fork_server/http_api/api.py`](../fork_server/http_api/api.py) | FastAPI app + 端點實作 |
| [`fork_server/http_api/auth.py`](../fork_server/http_api/auth.py) | Bearer token parsing and constant-time comparison |
| [`fork_server/http_api/errors.py`](../fork_server/http_api/errors.py) | OpenAI-style JSON error payload handlers |
| [`fork_server/http_api/privacy.py`](../fork_server/http_api/privacy.py) | prompt/context 與轉錄文字的 redacted/opt-in logging helper |
| [`fork_server/http_api/readiness.py`](../fork_server/http_api/readiness.py) | `/ready` payload/status helper |
| [`fork_server/http_api/task_router.py`](../fork_server/http_api/task_router.py) | task_id ↔ asyncio.Future 路由；合成 socket_id 管理 |
| [`fork_server/http_api/transcription_tasks.py`](../fork_server/http_api/transcription_tasks.py) | HTTP audio segmentation, language alias normalization, prompt/context normalization |
| [`fork_server/http_api/audio_decoder.py`](../fork_server/http_api/audio_decoder.py) | FFmpeg subprocess → 16k/f32/mono PCM |
| [`fork_server/http_api/openai_formatter.py`](../fork_server/http_api/openai_formatter.py) | 5 種 `response_format` 輸出 |
| [`fork_server/http_api/ws_send_with_http.py`](../fork_server/http_api/ws_send_with_http.py) | 結果分派；HTTP 攔截點 `try_resolve` |
| [`fork_server/http_api/serve.py`](../fork_server/http_api/serve.py) | uvicorn cotask 啟動 |
| [`fork_server/env_config.py`](../fork_server/env_config.py) | `CAPSWRITER_HTTP_API_*` 等環境變數綁定 |
| [`fork_server/bootstrap.py`](../fork_server/bootstrap.py) | `ForkedCapsWriterServer.start()` 並行 ws_send + http_serve |

---

## 10. 相容性承諾

- 端點與回應格式對齊 OpenAI Whisper API 規格；行為偏差皆列於 §7
- 環境變數命名前綴 `CAPSWRITER_HTTP_API_` 為穩定承諾，不更名
- 預設 disable 是穩定承諾；未啟用 HTTP API 時 server 行為與上游完全一致
