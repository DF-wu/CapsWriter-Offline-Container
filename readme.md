<div align="center">

<img src="docs/assets/logo.png" width="84" alt="CapsWriter icon">

# CapsWriter-Offline

**Hold CapsLock, speak, and release to type. Run speech recognition on your PC or share a server on your NAS.**

English · [繁體中文](README.zh-TW.md)

[![Release](https://img.shields.io/github/v/release/DF-wu/CapsWriter-Offline-Container?include_prereleases&label=release)](https://github.com/DF-wu/CapsWriter-Offline-Container/releases)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20MITNC--1.1-blue.svg)](LICENSE)
[![Support matrix](https://img.shields.io/badge/support-Windows%20%7C%20Linux%20%7C%20Intel%20Mac%20server-334155)](docs/en/support-security.md)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)
[![OpenAI compatible](https://img.shields.io/badge/OpenAI%20audio-compatible-10A37F)](docs/en/openai-api.md)

</div>

**Get started** · [Dictate on Windows](docs/en/getting-started.md#path-a-windows-desktop) · [Run a Linux server](docs/en/getting-started.md#path-c-linux-container-server) · [Use Musci on NVIDIA](docs/en/qwen-gguf-override.md#run-musci-on-nvidia)

**V4** · [Run an Intel Mac server](docs/en/macos-intel-server.md) · [Migrate from V3](docs/en/migration-v3-to-v4.md)

Download the Windows x64 ZIPs and checksums from the [V4.0.0 release](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0). Already running V2? Follow the [V2 → V3 migration guide](docs/en/migration-v2-to-v3.md).

<details>
<summary>Browse the full README</summary>

- [What it does](#what-it-does)
- [Two roles: Server and Client](#two-roles-server-and-client)
- [Which setup should I use?](#which-setup-should-i-use)
- [Quick start A: Windows desktop dictation](#quick-start-a-windows-desktop-dictation)
- [Quick start B: Linux Docker server](#quick-start-b-linux-docker-server)
- [Quick start C: Web, CLI, TUI and SDK clients](#quick-start-c-web-cli-tui-and-sdk-clients)
- [Everyday use](#everyday-use)
- [Choosing a model](#choosing-a-model)
- [Documentation map](#documentation-map)
- [FAQ](#faq)
- [Versions, upstream and license](#versions-upstream-and-license)
- [Star History](#star-history)

</details>

## What it does

| | Feature | Details |
|---|---|---|
| 🎙️ | **Dictation** | Hold CapsLock (or a mouse side button) in any text field, speak, release — the text is typed. A short press is still a normal CapsLock. |
| 🔒 | **Fully offline** | ASR, punctuation and number formatting run locally; audio never leaves your machine. LLM polishing is optional and can use local Ollama / LM Studio. |
| 📁 | **Files to subtitles** | Drop audio/video on the client to get `.srt`, `.txt`, `.json`; HTTP clients also get `.vtt`. |
| 🔥 | **Hotwords and rules** | `hot.txt` fixes names and jargon by phoneme similarity; `hot-rule.txt` applies regex replacements. |
| 🤖 | **LLM roles** | Start a sentence with a trigger word such as "translate" or "assistant" to translate, polish or answer. |
| 🐳 | **Docker server** | One command on Linux, models download automatically; CPU works, NVIDIA / Intel / AMD GPUs are optional. |
| 🔌 | **OpenAI-compatible API** | `POST /v1/audio/transcriptions` (`whisper-1`) — point an existing OpenAI SDK at a new base URL. |
| 🖥️ | **Many clients** | Windows / Linux X11 desktop, browser Web Console, no-GUI CLI, Textual TUI. |

<p align="center">
  <img src="assets/demo.png" width="860" alt="CapsWriter on Windows: the server window on the left shows model output; the client window on the right shows duration, latency and result for each recording">
  <br><sub>Real Windows session (from upstream): server on the left, client on the right; short-phrase latency is about 0.1–0.2 s.</sub>
</p>

## Two roles: Server and Client

![CapsWriter V3 architecture: desktop, Web, CLI, TUI and OpenAI SDK clients connect to a local CapsWriter Server](docs/assets/overview.svg)

<sub>Diagrams and screenshots use the Traditional Chinese UI; every label is explained in the text.</sub>

CapsWriter always consists of two cooperating programs:

| Component | Owns | Does not own |
|---|---|---|
| **Server** | Loads ASR models, decodes audio, applies server hotwords, schedules inference, produces transcripts/subtitles, reports health | No browser/terminal UI; never touches the user's clipboard or global shortcuts |
| **Client** | Records or picks files, sends audio, shows/saves results; the desktop client also owns tray, hotkeys and typing | Does not load models or run ASR inference |

The server exposes two interfaces for different clients:

| Interface | Default | Used by |
|---|---:|---|
| WebSocket `ws://127.0.0.1:6016` | On | Windows / Linux X11 desktop client |
| OpenAI-compatible HTTP `http://127.0.0.1:6017` | **Off; explicit opt-in** | Web Console, CLI, TUI, OpenAI SDK, curl |
| Web Console (web profile) `http://127.0.0.1:8080` | Optional | UI only; inference still runs on the server behind `:6017` |

> [!TIP]
> Web, CLI and TUI are **not** separate recognition engines — they all need a
> CapsWriter server with the HTTP API enabled. The desktop client talks WebSocket
> and normally needs no HTTP API. See
> [Server and client roles](docs/en/server-and-clients.md).

## Which setup should I use?

| I want to… | Server runs on | Client | Start here |
|---|---|---|---|
| Dictate on my own Windows PC | The same PC (`start_server.exe`) | Desktop client (`start_client.exe`) | [Quick start A](#quick-start-a-windows-desktop-dictation) |
| Share one Linux box / NAS with several computers | Linux Docker | Desktop clients, Web, CLI | [Quick start B](#quick-start-b-linux-docker-server) → [C](#quick-start-c-web-cli-tui-and-sdk-clients) |
| Record or upload in a browser | Any server with HTTP enabled | Web Console | [Quick start C](#quick-start-c-web-cli-tui-and-sdk-clients) |
| Batch-transcribe from scripts / SSH / CI | Any server with HTTP enabled | CLI | [CLI guide](docs/en/cli-client.md) |
| Move existing OpenAI Whisper code on-prem | Any server with HTTP enabled | OpenAI SDK / curl | [API guide](docs/en/openai-api.md) |
| Dictate on a Linux desktop | The same Linux machine (source) | Linux X11 desktop client | [Getting started: Linux X11](docs/en/getting-started.md) |
| Run Musci locally on Intel Ventura | Headless native V4 CPU or Radeon server | Local CapsWriter WebSocket client | [Native Intel Mac server](docs/en/macos-intel-server.md) |

## Quick start A: Windows desktop dictation

### 1. Download and extract

Download `CapsWriter-Offline-windows-x86_64.zip` from
[V4.0.0 release](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0) and
extract the **whole folder** to a normal path such as `D:\CapsWriter-Offline`. Verify
it with the attached `SHA256SUMS` if you like.

| Release file | Choose it when |
|---|---|
| `CapsWriter-Offline-windows-x86_64.zip` | Server and client on this PC (fully offline, single machine) |
| `CapsWriter-Offline-Client-windows-x86_64.zip` | The server already runs elsewhere, e.g. [Docker on Linux](#quick-start-b-linux-docker-server). Client only, about a third of the size; skip step 2 and set the server address in step 3 |
| `CapsWriter-Offline-source.zip` | Source code at the release tag |

The full package contains two programs with different jobs — never move one EXE out on its own:

```text
CapsWriter-Offline/
├─ start_server.exe      ← Server: loads the model, recognizes speech
├─ start_client.exe      ← Client: tray, hotkeys, recording, typing
├─ config_server.py      ← shipped server defaults (model, ports…)
├─ config_client.py      ← shipped client defaults (hotkeys, hotwords, LLM…)
├─ hot.txt / hot-rule.txt / hot-server.txt, LLM/   ← shipped defaults
├─ models/               ← put models here (empty in the ZIP)
└─ user/                 ← YOUR settings, hotwords and LLM roles (created on first start)
```

Edit the files in `user/`, never the shipped defaults: the ZIP never contains `user/`
(or `models/`), so you can upgrade by extracting a new release over the old folder.
For the first migration from a release without `user/`, extract into a **separate new folder**,
then run `start_client.exe --import-config <old folder>` from that new folder, using the
intact old folder as the source. Do not extract over it before importing. Subsequent
in-place upgrades are safe once your customizations live in `user/`.
See [upgrade-safe settings](docs/en/user-config.md).

### 2. Add the model and GGUF runtime

To keep the download small, the ZIP does **not** include models, llama.cpp DLLs or
FFmpeg. The default Qwen3-ASR model needs two SHA-256-pinned downloads:

| Download | Extract to |
|---|---|
| [`Qwen3-ASR-1.7B-q5_k.zip`](https://github.com/HaujetZhao/CapsWriter-Offline/releases/download/models/Qwen3-ASR-1.7B-q5_k.zip) (~1.8 GB) | `models/Qwen3-ASR/`, giving `models/Qwen3-ASR/Qwen3-ASR-1.7B/` |
| [`llama-b7798-bin-win-vulkan-x64.zip`](https://github.com/ggml-org/llama.cpp/releases/download/b7798/llama-b7798-bin-win-vulkan-x64.zip) | copy its `*.dll` files into `core/server/engines/llama/bin/` |

The [desktop portability guide](docs/en/desktop-portability.md#prepare-a-downloaded-windows-package)
has a PowerShell block that downloads, verifies and places both for you. For file
transcription, add a trusted `ffmpeg.exe` (and `ffprobe.exe`) to `PATH` or the
package root; microphone dictation does not need it.

### 3. Start the server, then the client

1. Double-click `start_server.exe` and wait until the model has loaded ("开始服务").
2. Double-click `start_client.exe`; the CapsWriter icon appears in the tray.

On first use, or whenever you want to change something, run
`start_client.exe --settings` or choose **設定 (Settings)** from the tray menu:

<table>
  <tr>
    <td width="50%"><img src="docs/assets/desktop-settings-connection.png" alt="Settings, Connection tab: server host 127.0.0.1, WebSocket port 6016, a Test server connection button, recognition language auto"></td>
    <td width="50%"><img src="docs/assets/desktop-settings-recording.png" alt="Settings, Recording and shortcuts tab: microphone picker, 0.3 s hold threshold, shortcut table listing caps_lock and mouse x2"></td>
  </tr>
  <tr>
    <td><b>Connection</b>: use <code>127.0.0.1</code> when the server is on this PC, otherwise its IP or hostname; click the connection test.</td>
    <td><b>Recording &amp; shortcuts</b>: choose a microphone, tune the hold time, add or disable keyboard / mouse shortcuts.</td>
  </tr>
</table>

<sub>Real rendering of the same Tk settings window on Linux (Xvfb); Windows uses its native theme and fonts.</sub>

Save and restart the client. Settings live in
`%LOCALAPPDATA%\CapsWriter\client-settings.json` and only store the fields you changed;
everything else comes from `user/config_client.py` and then `config_client.py`. See [daily settings](docs/settings.md).

### 4. Talk

![Four dictation steps: click into a text field, hold CapsLock and speak, release, text is typed](docs/assets/dictation-flow.svg)

> [!NOTE]
> The release ZIPs are built by the GitHub Actions `windows-package` workflow: a hash-locked
> PyInstaller build that is moved out of the checkout, zipped and re-extracted with
> reparse points rejected, then every EXE passes `--artifact-self-check` (the client-only
> package also proves it carries no server runtime). Please still
> confirm microphone, tray, hotkeys, model and GPU on your own PC. To build it
> yourself, see [BUILD_GUIDE](assets/BUILD_GUIDE.md).

## Quick start B: Linux Docker server

Requirements: `linux/amd64`, Docker Engine with the Compose plugin, and a few GB for models. GPUs are optional.

```bash
git clone --branch fork-v4.0.0 --depth 1 https://github.com/DF-wu/CapsWriter-Offline-Container.git
cd CapsWriter-Offline-Container
cp .env.example .env
release_commit=$(git rev-parse HEAD)
sed -i -E "/^CAPSWRITER_(SERVER|WEB)_IMAGE=ghcr[.]io\/df-wu\//s/:latest$/:sha-$release_commit/" .env
cp hot-server.example.txt hot-server.txt
docker compose up -d capswriter-server
docker compose logs -f capswriter-server   # the first start downloads the model
```

A desktop client on the Docker host can now connect to `127.0.0.1:6016`. For a client on another computer, set `CAPSWRITER_SERVER_PUBLISH_HOST` to the server's LAN IP, recreate the service, and enter that IP in the client's connection settings. [Deployment guide](docs/en/deployment.md)

All deployment options live in **one [`docker-compose.yml`](docker-compose.yml)**.
Uncomment its NVIDIA or DRI hardware block when needed; model selection, storage
and settings use `.env`. Web is optional via `docker compose --profile web up -d`.
See the [single-file guide and migration notes](docs/compose.md).

Tesla P4 users can opt into the SM61 CUDA runtime with
`CAPSWRITER_TESLA_P4_OPTIMIZATION=true`; the default is `false`, retaining
the original CPU/Vulkan selection. See the [P4 guide](docs/tesla-p4.md).

The optional [NVIDIA pre-boost](docs/nvidia-boost.md) uses the same file's
commented NVIDIA_BOOST permissions block. It remains off, with non-root appuser,
unless explicitly enabled. P4 inference does not need that privilege block.

### Enable the HTTP API (for Web / CLI / TUI / SDK)

Set in `.env`:

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_KEY=replace-with-a-long-random-token
CAPSWRITER_HTTP_API_PUBLISH_HOST=127.0.0.1
CAPSWRITER_HTTP_API_PORT=6017
# Only separate frontends and development servers need CORS. Omit the next line for the integrated console.
CAPSWRITER_HTTP_API_CORS_ORIGINS=http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:5173,http://localhost:5173
```

The HTTP mapping under `ports:` is already present and defaults to host loopback; the API
listener remains disabled until the flag is enabled. Recreate and check. `/health` only means the process is alive; `/ready` means the model can accept audio.

```bash
docker compose up -d --force-recreate capswriter-server
curl http://127.0.0.1:6017/health
curl http://127.0.0.1:6017/ready
```

> [!WARNING]
> When exposing HTTP beyond loopback, keep the API key and put the server behind a
> TLS reverse proxy or a private overlay network (e.g. Tailscale). See
> [support and security](docs/en/support-security.md).

## Quick start C: Web, CLI, TUI and SDK clients

These examples assume the HTTP API is at `http://127.0.0.1:6017` with the key
`replace-with-a-long-random-token`.

### Web Console: record or upload in a browser

With the HTTP API enabled on a v4 server, open `http://127.0.0.1:6017/` and enter your key to view status, inspect recent events and test transcription. Set `CAPSWRITER_SETTINGS_ENABLE=true` to manage settings. [Web deployment](docs/en/web-console.md) · [v4 development record](docs/V4.md)

For a separate frontend, keep the CORS setting above, run the following command and open `http://127.0.0.1:8080`. This example runs the browser and server on the same machine.

```bash
CAPSWRITER_WEB_API_BASE=http://127.0.0.1:6017 \
  docker compose --profile web up -d capswriter-web
```

Development mode for frontend work (Node.js 24):

```bash
cd client/web
npm ci --no-audit --no-fund
npm run dev      # open http://127.0.0.1:5173
```

### CLI: scripts and batches

Needs only the Python 3.10+ standard library:

```bash
export CAPSWRITER_API_BASE=http://127.0.0.1:6017
export CAPSWRITER_HTTP_API_KEY=replace-with-a-long-random-token
python client/cli/capswriter_cli.py ready
python client/cli/capswriter_cli.py transcribe meeting.wav --format text
python client/cli/capswriter_cli.py transcribe audio/*.mp3 --format srt --output-dir subs/
```

![Real CLI output: health reports qwen_asr, a Chinese clip as text, an English clip as SRT, and a two-file VTT batch](docs/assets/cli-demo.svg)

### TUI: a terminal workbench

```bash
python3.12 -m venv .venv-tui
.venv-tui/bin/python -m pip install \
  --require-hashes --only-binary=:all: \
  --requirement requirements/tui.lock
.venv-tui/bin/python -m client.tui --base-url http://127.0.0.1:6017
```

Paste the key into the memory-only API key field, press **F5** to check the server,
enter a file path, **Ctrl+T** to transcribe and **Ctrl+S** to save.

![Real CapsWriter TUI: server diagnostics all OK at the top, zh.wav and options bottom-left, the transcript 開放時間：早上九點至下午五點。 bottom-right](docs/assets/tui-transcript.svg)

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:6017/v1", api_key="replace-with-a-long-random-token")
with open("meeting.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

Formats: `text`, `json`, `verbose_json`, `srt`, `vtt`. Translation, streaming and
diarization are not supported. See the [OpenAI-compatible API](docs/en/openai-api.md).

## Everyday use

Full illustrated walkthrough: **[Usage guide](docs/en/usage.md)**. Highlights:

| I want to… | Do this |
|---|---|
| Dictate | Hold CapsLock or mouse X2, speak, release; a short press keeps its normal function |
| Turn a video into subtitles | Drop the file on `start_client.exe`; `.srt` / `.txt` / `.json` appear next to it |
| Fix subtitle typos | Edit the `.txt` and drop it back; a new `.srt` is aligned to the original timing |
| Get names right | Add one term per line to `hot.txt`; it reloads within ~3 s |
| Always replace something | Add `pattern = replacement` (regex) to `hot-rule.txt` |
| Translate by voice | Start with the role's trigger word, e.g. "翻译…" (configure `LLM/*.py` first) |
| Output Traditional Chinese | Settings → Output → convert to Traditional (`zh-tw` / `zh-hk` available) |
| Review what I said today | Tray → **日记 (Diary)**: daily Markdown with recordings |
| Stop LLM output | Press `Esc` |

Tray menu: **Settings**, copy result, diary, context, hotwords, clear memory, restart audio, restart, exit.

## Choosing a model

| Model (`model_type`) | Weight download | Notes | Docker auto-download |
|---|---:|---|:---:|
| **Qwen3-ASR 1.7B** (`qwen_asr`, default) | 1.95 GB | Primary engine for mixed-language dictation, with Vulkan/CUDA acceleration | ✅ |
| **Fun-ASR-Nano** (`fun_asr_nano`) | 0.83 GB | Secondary engine for lower-resource systems and server hotwords | ✅ |
| [Cohere Transcribe 2](docs/en/cohere-transcribe-2.md) (`cohere-transcribe-2.0`) | 1.25–2.31 GB | v4 Linux x86-64 Docker, CPU or CUDA, 14 languages. Select Q6_K (default), Q8_0 or Q4_K with `CAPSWRITER_COHERE_QUANTIZATION` | ✅ |
| [Cohere Transcribe 2 Nano](docs/en/cohere-transcribe-2.md) (`cohere-transcribe-2.0-nano`) | 504 MB | Smaller Q8_0 model for the same v4 server | ✅ |

Docker selects with `CAPSWRITER_MODEL_TYPE`. Windows uses `ServerConfig.model_type` in
`user/config_server.py`. The native Windows server supports Qwen and Fun-ASR from the
[upstream model release](https://github.com/HaujetZhao/CapsWriter-Offline/releases/tag/models).

When upgrading a SenseVoice or Paraformer deployment, replace its model selection
with `qwen_asr` or `fun_asr_nano` before starting V3. Keep the V2 model volume or a separate backup for rollback. V3 removes superseded managed weights from its active volume.

## Documentation map

| Reader | Documents |
|---|---|
| New users | [Server and client roles](docs/en/server-and-clients.md) → [Getting started](docs/en/getting-started.md) → [Usage guide](docs/en/usage.md) |
| Windows users | [Desktop portability](docs/en/desktop-portability.md) · [Daily settings](docs/settings.md) |
| Server operators | [Deployment](docs/en/deployment.md) · [Support and security](docs/en/support-security.md) · [Troubleshooting](docs/en/troubleshooting.md) |
| Clients | [Web Console](docs/en/web-console.md) · [CLI](docs/en/cli-client.md) · [TUI](docs/en/tui.md) · [OpenAI-compatible API](docs/en/openai-api.md) |
| Releases | [Release notes](docs/en/release-notes.md) · [Version policy](docs/en/versioning.md) · [Verification](docs/verification.md) |
| V3 reviewers | [V3 design and readiness](docs/en/v3-readiness.md) |
| Developers | [Development](docs/development.md) · [V4 system architecture](docs/en/architecture.md) · [Upstream sync](docs/upstream-sync-guide.md) · [Docs home](docs/en/README.md) |

Upstream's own guides for hotwords, LLM roles and file transcription are in
Simplified Chinese under [`docs/`](docs/).

## FAQ

<details>
<summary><b>Nothing happens when I hold CapsLock</b></summary>

Check that the server window shows the model loaded and the client window says it
connected ("已连接服务端"). To type into programs running as administrator (Task Manager,
some games) the client must also run as administrator. Logs: `logs/client_latest.log`
and `logs/server_latest.log`.
</details>

<details>
<summary><b>Docker stays in "starting"</b></summary>

The first start downloads 1–2 GB of models; the healthcheck allows 20 minutes. Follow
`docker compose logs -f capswriter-server`; with HTTP enabled, `/ready` lists what is
not ready yet. See [troubleshooting](docs/en/troubleshooting.md).
</details>

<details>
<summary><b>The Web Console reports CORS or 401</b></summary>

CORS: add the Web origin (e.g. `http://127.0.0.1:8080`) to
`CAPSWRITER_HTTP_API_CORS_ORIGINS` and recreate the server. 401: the key entered in the
Web UI must match the server's `CAPSWRITER_HTTP_API_KEY`.
</details>

<details>
<summary><b>Do hotkeys work on Linux?</b></summary>

On X11 only; Wayland and headless sessions have no reliable global hotkeys. X11 cannot
suppress a single key, so CapsLock will still toggle — F12 or a mouse side button works
better.
</details>

<details>
<summary><b>Do I need a GPU?</b></summary>

No. CPU works. Response time depends on your model, audio and hardware; compare
CPU/GPU or Fun-ASR-Nano with a known clip on your own system.
</details>

## Versions, upstream and license

- The release tag is `fork-v4.0.0`. The HTTP endpoints `/health` and `/ready` report `fork_version: "4.0.0"` alongside the upstream `version: "2.6"`. [Version policy](docs/en/versioning.md)
- Linux server and Web images use the GHCR tag `sha-<full commit>`. For a reproducible deployment, pin the image digests listed on the [V4.0.0 release](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0).
- This fork is based on [HaujetZhao/CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline).
  Models, inference algorithms and the desktop experience come from upstream; the fork
  adds cross-platform deployment, the HTTP API, extra clients, safety limits and the
  release pipeline. If you like it, please support
  [the upstream author](https://github.com/HaujetZhao/CapsWriter-Offline) too.

License: code from upstream stays under MIT. DF-wu's contributions to this fork use [MITNC-1.1](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE) (MIT + No Capture),
a source-available license that allows commercial use but excludes AI companies that meet its "Excluded Party" conditions.
See [LICENSE](LICENSE) for the scope and both texts.

## Star History

<a href="https://www.star-history.com/?repos=DF-wu/CapsWriter-Offline-Container&amp;type=date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=DF-wu/CapsWriter-Offline-Container&amp;type=Date&amp;theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=DF-wu/CapsWriter-Offline-Container&amp;type=Date" />
    <img alt="GitHub stars over time for DF-wu/CapsWriter-Offline-Container" src="https://api.star-history.com/svg?repos=DF-wu/CapsWriter-Offline-Container&amp;type=Date" />
  </picture>
</a>
