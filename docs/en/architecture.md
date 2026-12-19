# CapsWriter V4 system architecture

[Documentation home](README.md) · [繁體中文](../zh-TW/architecture.md) · [Getting started](getting-started.md) · [V3 → V4 migration](migration-v3-to-v4.md)

The desktop client captures speech and delivers text to the foreground application. The server owns speech recognition. You can run both on one Windows machine, point the desktop at a GPU server, or use that server's optional HTTP API from a browser or a script. All clients of one server instance share its selected ASR model.

## Clients and network boundaries

```mermaid
flowchart TB
    accTitle: Client connections and server processes
    accDescr: The desktop uses WebSocket. Browsers, terminal clients and SDKs use HTTP. Both paths feed one recognizer.
    desktop["Desktop"] -->|PCM| ws["WebSocket<br/>6016"]
    web["Optional Web UI<br/>8080"] -->|Page| browser["Browser"]
    browser --> http["HTTP API + Web<br/>6017"]
    tools["CLI / TUI<br/>SDK"] --> http
    ws --> tasks["Task queue"]
    http --> tasks
    tasks --> worker["ASR worker"]
```

| Client | Input and transport | Where the result goes |
|---|---|---|
| Desktop | Global shortcut and microphone, or a dropped media file. Sends PCM frames over WebSocket. | Types or pastes dictation, offers recovery from the tray, or writes transcript and subtitle files beside the input. [Desktop guide](usage.md) |
| Web Console | The browser records or selects a file. The HTTP server serves the UI on 6017. A separate Nginx image remains optional. The **browser** uploads directly to its configured API root. | The user can edit and download text, retrieve the original response, or reopen a browser history entry. [Web guide](web-console.md) |
| CLI / TUI | The CLI submits files and batches from a shell. The TUI accepts a file or an optional microphone recording. Both use HTTP. | Standard output or explicit output files for the CLI, a keyboard-driven review and save workflow for the TUI. [CLI](cli-client.md) · [TUI](tui.md) |
| OpenAI SDK / curl | Multipart upload to `POST /v1/audio/transcriptions`. The API model name `whisper-1` maps to the server's configured recognizer. | One complete response in JSON, verbose JSON, plain text, SRT or VTT. [HTTP API](openai-api.md) |

Compose publishes the host ports on loopback by default. Enabling HTTP also serves the console. A browser opened on a second machine needs an API root reachable from that machine and an allowed browser origin. The native WebSocket listener has its own access boundary. HTTP Bearer authentication applies to HTTP routes, so remote desktop access needs a trusted network or an authenticated tunnel. [Deployment](deployment.md) · [Compose settings](../compose.md)

## From speech to text

**Desktop dictation.** A shortcut press starts a recording and, on Windows, captures the foreground window identity. The recorder retains ownership until the take is sent or cancelled. It sends JSON frames carrying base64-encoded, 16 kHz mono float32 PCM and a task ID. Releasing the shortcut sends the final marker. An input overflow or disconnect cancels an incomplete take. A reconnect serves subsequent takes. At delivery, the client applies its enabled hotword and replacement rules. If the target window changed, the transcript remains available for explicit copying. An enabled LLM role can send text and configured context to its own provider for polishing. [Recorder](../../core/client/audio/recorder.py) · [Result processing](../../core/client/output/result_processor.py) · [LLM roles](usage.md)

**Desktop file transcription.** The file client uses FFmpeg on the client machine, sends audio over WebSocket, and receives results while the upload is in progress. It applies a final-result timeout after sending. The result handler writes the enabled output formats next to the media, including timing data used to regenerate subtitles from corrected text. [File transcription](../../core/client/transcribe/file_transcriber.py) · [Result files](../../core/client/transcribe/result_handler.py)

**HTTP transcription.** The API admits a request, validates the multipart form, and runs FFmpeg on the server. It slices decoded PCM into overlapping tasks. A synthetic socket identity associates those tasks with the waiting HTTP request. The adapter enqueues them directly in the same input queue used by WebSocket. The return router matches the final result to the waiting HTTP request, while desktop results go back to the originating WebSocket. [HTTP task router](../../fork_server/http_api/task_router.py) · [Result routing](../../fork_server/http_api/ws_send_with_http.py)

```mermaid
sequenceDiagram
    accTitle: From multipart upload to final transcription
    accDescr: The HTTP API sends decoded tasks directly to the worker and waits for the matching result.
    participant API as HTTP API
    participant Worker as ASR worker
    Note over API: Accept upload<br/>Decode with FFmpeg
    loop Per segment
        API->>Worker: Queue audio
        Worker->>Worker: Decode<br/>Merge overlap
        Worker-->>API: Queue result
    end
    Note over API: Match request<br/>Return transcript
```

The worker keys each session by **(socket ID, task ID)**. It keeps segments in order within a session and rotates across queued sessions. It merges overlapping text or timed tokens, then finalizes formatting. File tasks can use a forced aligner when the recognizer lacks timestamps. If there are no timed tokens at finalization, the pipeline can distribute character times across the audio duration. Subtitle timestamps can therefore be approximate. Leave the language hint empty or choose automatic for mixed Mandarin and English. The `language` field in verbose JSON reports request metadata. [Recognition pipeline](../../core/server/worker/pipeline.py) · [Language and timestamps](openai-api.md)

## Startup and model lifecycle

| Deployment | How the server becomes ready |
|---|---|
| Windows full package | The universal launcher seeds upgrade-safe user files, resolves native settings and starts the recognizer child with locally installed weights. It starts the HTTP sidecar when enabled. The client-only package connects to an existing server. [Native launcher](../../start_server_universal.py) |
| Docker server | The entrypoint resolves saved settings and environment overrides, selects a backend, and verifies or installs assets. On the split-model GPU path it probes engine construction before serving traffic. Supported fallback paths bootstrap and probe CPU if GPU setup fails. Explicit Tesla P4 CUDA or full-GGUF CUDA requires its matching runtime and device. [Entrypoint](../../docker/server/entrypoint.sh) · [Backend choices](deployment.md) |

The parent starts the recognizer child and waits for model initialization, then runs the WebSocket listener. With HTTP enabled, FastAPI/Uvicorn and WebSocket run as supervised tasks on the parent's event loop. When one listener exits, the shared shutdown path stops the other listener and releases the worker. [Server bootstrap](../../fork_server/bootstrap.py) · [Process manager](../../core/server/worker/process_manager.py)

| Selection | Execution |
|---|---|
| Official Qwen3-ASR, the default | `CAPSWRITER_MODEL_TYPE=qwen_asr` with empty GGUF source and digest. Two ONNX encoder files and a GGUF decoder form one checkpoint. The Qwen preset controls placement of the split stages. |
| Fun-ASR-Nano | `CAPSWRITER_MODEL_TYPE=fun_asr_nano`. An ONNX encoder/adaptor and CTC stage, a GGUF decoder and a token file form the low-latency option. |
| Full-audio Qwen GGUF, including Musci Q4_K and Q8_0 | Select a source with `CAPSWRITER_QWEN_GGUF_SOURCE`. The worker adapter manages a private CrispASR process. The standard server image runs it on CPU by default or on an exposed NVIDIA GPU when `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`. [GGUF deployment](qwen-gguf-override.md) |
| [Cohere Transcribe 2](cohere-transcribe-2.md) | Linux amd64 containers use CrispASR’s `cohere_v2` on CPU or CUDA. Standard defaults to Q6_K. |

**Disk.** The Docker bootstrap keeps one active set of managed ASR weights in `/app/models`. A switch removes superseded weights before downloading the selected set. Matching verified files can be reused offline when the runtime is also available. A failed download leaves the new selection pending until a successful retry. The independent imports volume preserves user-supplied GGUFs. Concurrent servers using different models need separate active model volumes. [Model storage](deployment.md) · [Asset preparation](../../docker/server/download_models.py)

**Memory.** The recognizer normally holds the loaded model between requests. A positive `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS` releases model resources after the worker queues are idle for the configured interval. The next audio task reloads the selected model from disk and pays the wake-up cost within its deadline. This leaves the selected disk files intact. [Idle unload and GPU measurements](qwen-gguf-override.md)

## Capacity, failure and observability

| Boundary | What the user or operator sees |
|---|---|
| WebSocket ingress | One active stream per connection. A connection limit, frame limit and cumulative audio limit bound incoming work. A full worker queue applies backpressure. Slow peers have bounded output buffers. [WebSocket ingress](../../core/server/connection/ws_recv.py) |
| HTTP admission | Defaults allow two active uploads/decodes and four waiting callers. Overflow returns `429`. The default 600-second request deadline covers queueing, decode, inference and returning the result. On cancellation, late results are discarded. [HTTP limits](openai-api.md) |
| Process boundary | The input queue, the child-local scheduling buffer and the output queue each hold at most eight items. A worker audio task carries up to 64 seconds of PCM including overlap. A watchdog monitors synchronous inference and stops a stalled worker so the deployment supervisor can recover. [Queue bounds](../../core/server/queue_limits.py) · [Scheduling](../../core/server/worker/task_handler.py) |
| Operational checks | `/health` shows the HTTP process is responding. `/ready` checks the router binding, worker liveness and FFmpeg availability. Reading readiness leaves an idle model asleep. A transcription of a known recording checks the complete path, including the first reload. [Readiness checks](../../fork_server/http_api/readiness.py) · [Troubleshooting](troubleshooting.md) |

## Settings, storage and privacy

| Owner | What persists and who can see it |
|---|---|
| Windows installation and profile | `user/` holds Python overrides, personal hotwords and LLM roles. The settings UI saves client preferences in the user's profile. Diary entries, saved recordings and file outputs follow the client settings. Release ZIPs omit `user/`. [Upgrade-safe settings](user-config.md) |
| Docker volumes | `/app/models` stores active weights and runtime caches, `/app/model-imports` preserves local GGUFs, `/app/logs` holds logs and `/app/settings` holds server settings. Compose mounts the operator's `hot-server.txt` read-only for engines that support recognition hints. [Volume definitions](../../docker-compose.yml) |
| Server configuration | For supported daily fields an explicit environment value takes precedence over saved JSON and defaults. A blank Compose value delegates that field to saved settings. Enabling settings management requires the HTTP API and a key. Web/TUI edits use a revision to detect concurrent writes and expose the values for the next server start. [Settings and precedence](../settings.md) |
| Browser and terminal | Web settings and up to 20 plaintext transcript/raw history records use that browser's local storage. A key entered in the UI stays in page memory. The TUI can hold a failed microphone upload for an in-session retry and removes its temporary recording at normal exit. [Web storage](web-console.md) · [TUI storage](tui.md) |

On the HTTP path, transcript and prompt logging is disabled by default. Desktop WebSocket tasks follow their own output policy. A static Web configuration containing a token exposes it to every browser that can load the page. Optional desktop LLM roles have their own endpoint and credentials and can send recognized text outside the ASR server. [HTTP privacy](openai-api.md) · [Web credentials](web-console.md) · [Desktop roles](usage.md)

## Build, test and distribution

| Stage | What it delivers |
|---|---|
| Pull request checks | CI checks the source, Compose variants, HTTP contract, lifecycle and TUI. The portability workflow tests Windows and Linux and builds two Windows x64 ZIPs. [CI](../../.github/workflows/ci.yml) · [Portability](../../.github/workflows/portability.yml) |
| Linux container publication | Separate workflows build the `linux/amd64` server and Web Console images from `master`. Each publishes a commit tag to GHCR, and promotes the verified digest to `latest` after rechecking the branch tip. [Server image](../../.github/workflows/publish-server-image.yml) · [Web image](../../.github/workflows/publish-web-image.yml) |
| Tagged desktop release | A `fork-v*` release tag on a reviewed `master` commit triggers fresh gates and creates a draft with the Windows x64 full and client-only ZIPs, source ZIP and checksums. A maintainer verifies and publishes the packages and validation record on the [release page](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0). The Linux X11 desktop client can also run from source. [Release workflow](../../.github/workflows/release.yml) · [Platform support](desktop-portability.md) |

## Where to make a change

| Responsibility | Code entry points |
|---|---|
| Shortcut, recording, window delivery | [Shortcut handling](../../core/client/shortcut/event_handler.py) · [Microphone runner](../../core/client/manager/mic_runner.py) · [Text output](../../core/client/output/text_output.py) |
| Protocol, sessions, dispatch | [Desktop messages](../../core/protocol.py) · [Worker state](../../core/server/state.py) · [Result dispatcher](../../core/server/connection/result_dispatcher.py) |
| HTTP and Web/terminal integrations | [FastAPI routes](../../fork_server/http_api/api.py) · [HTTP result router](../../fork_server/http_api/task_router.py) · [Browser API](../../client/web/src/api/capswriter.ts) · [CLI](../../client/cli/capswriter_cli.py) · [TUI](../../client/tui/api.py) |
| Models and GPU lifecycle | [Engine factory](../../core/server/engines/factory.py) · [Model loader](../../core/server/worker/model_loader.py) · [CrispASR adapter](../../core/server/engines/qwen_full_gguf.py) |
| Deployment, regression and upstream sync | [Compose](../../docker-compose.yml) · [Verification](../verification.md) · [Fork integration internals](../architecture.md) · [Upstream sync guide](../upstream-sync-guide.md) |
