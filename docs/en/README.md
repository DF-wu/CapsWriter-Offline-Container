# CapsWriter documentation

> English · [繁體中文](../zh-TW/README.md) · [Project README](../../readme.md)

Start with one successful dictation. The server runs recognition. The client records or selects the audio and delivers the transcript.

## Choose by deployment

| I want to… | Start here |
|---|---|
| Upgrade an existing v3 installation | [Back up, migrate, verify, and roll back](migration-v3-to-v4.md) |
| Upgrade an existing V2 installation | [Back up, migrate, verify and roll back](migration-v2-to-v3.md) |
| Dictate my first sentence on Windows | [Choose a package, test the microphone, and type into an app](getting-started.md#path-a-windows-desktop) |
| Run the V3 server on Linux or a NAS | [Deploy the release image and check readiness](getting-started.md#path-c-linux-container-server) |
| Run a local server on Intel Ventura | [Build, verify and serve Musci on CPU or Radeon](macos-intel-server.md) |
| Dictate in Mandarin and English on NVIDIA | [Configure Musci Q8_0, automatic detection, and idle unloading](qwen-gguf-override.md#run-musci-on-nvidia) |
| Run Cohere Transcribe 2 or Nano | [Set up local v4 CPU or CUDA inference](cohere-transcribe-2.md) |
| Upload, edit, and download in a browser | [Connect the Web Console and export TXT or the original subtitles](web-console.md) |
| Use a shortcut on a Linux X11 desktop | [Set up the desktop client](getting-started.md#path-b-linux-x11-desktop) |

After your first transcript, see the [illustrated usage guide](usage.md) for hotwords, subtitles, the tray and the diary. To change your input device or output behavior, open [daily settings](../settings.md).

## Server documentation

| I need to… | Read |
|---|---|
| Trace audio from the client through the worker and back | [V3 system architecture](architecture.md) |
| Start Docker, Windows native, or a source server | [Deployment](deployment.md) · [Intel Mac server](macos-intel-server.md) |
| Enable HTTP `6017` for Web/CLI/TUI/SDK | [OpenAI-compatible API](openai-api.md) |
| Understand WebSocket `6016`, HTTP `6017`, and readiness | [Server and client roles](server-and-clients.md#server-interfaces) |
| Configure exposure, authentication, privacy, or hardware claims | [Support and security](support-security.md) |
| Fix model, container, readiness, or API failures | [Troubleshooting](troubleshooting.md) |

## Client documentation

| Client | Server connection | Guide | Client-owned behavior |
|---|---|---|---|
| Windows/Linux X11 desktop | WebSocket `6016` | [Desktop portability](desktop-portability.md) | Tray, hotkeys, microphone, files, text injection |
| Web Console | HTTP `6017` | [Web Console guide](web-console.md) | Browser recording, history, downloads, browser/OS TTS |
| No-GUI CLI | HTTP `6017` | [CLI reference](cli-client.md) | File/batch automation, atomic output, optional OS TTS |
| Textual TUI | HTTP `6017` | [TUI guide](tui.md) | Keyboard workflow, files, optional native microphone, save |
| OpenAI SDK/curl | HTTP `6017/v1` | [API guide](openai-api.md) | Integration-specific file upload and result handling |

No client above contains an ASR model. Web/CLI/TUI/SDK require the opt-in HTTP
API; the desktop client uses WebSocket and normally does not.

## Operations and release documentation

| Document | Audience and purpose |
|---|---|
| [V3 feature assessment (Traditional Chinese)](../reports/v3-feature-opportunities.md) | Proposed features, their priority and acceptance scenarios |
| [ASR quality evaluation](asr-benchmark.md) | Compare mixed-language errors, whole utterances missed, and spurious output on quiet clips |
| [V3 design and readiness](v3-readiness.md) | Reviewers checking product requirements, design decisions and acceptance evidence |
| [Community Qwen3-ASR GGUF](qwen-gguf-override.md) | Operators using Musci or another compatible full-audio checkpoint |
| [Release notes](release-notes.md) | Users reviewing changes, migration, limits, and release evidence |
| [Releasing](releasing.md) | Maintainers cutting a release: asset matrix, CI gates, draft workflow |
| [Upgrade-safe settings](user-config.md) | Windows users keeping settings, hotwords and LLM roles across upgrades |
| [Troubleshooting](troubleshooting.md) | Users/operators following a server-first diagnostic ladder |
| [Verification and cleanup](../verification.md) | Contributors and release operators |
| [Version and maintenance policy](versioning.md) | Maintainers and users planning upgrades |
| [Fork integration and upstream touchpoints](../architecture.md) | Contributors changing server, sidecar, or routing integration |
| [Current fork state](../state-of-fork.md) | Reviewers checking implementation and evidence inventory |
| [Upstream synchronization](../upstream-sync-guide.md) | Maintainers merging released upstream changes |
| [Upstream product changelog](../CHANGELOG.md) | Recognition-engine and upstream desktop history |

[Development environment and commands](../development.md)
