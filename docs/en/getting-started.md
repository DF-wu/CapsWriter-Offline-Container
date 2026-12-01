# Getting started

> [Documentation home](README.md) · [繁體中文](../zh-TW/getting-started.md) · [Troubleshooting](troubleshooting.md)

The CapsWriter server runs speech recognition. A client records audio, sends a file, or displays a transcript. Several clients can share one server.

| What would you like to do first? | Start here |
|---|---|
| Dictate into a Windows editor, browser, or chat window | [Windows desktop practice](#path-a-windows-desktop) |
| Use a global shortcut on a Linux X11 desktop | [Linux desktop setup](#path-b-linux-x11-desktop) |
| Run recognition on a Linux host or NAS | [Docker deployment](#path-c-linux-container-server) |
| Transcribe with a browser or terminal using an existing server | [Connect a client](#connect-a-client) |

The four-second practice recording, recent transcripts, edited TXT export, and Musci CUDA option require a V3 build containing those features. To try the pull request, download the Windows package from a successful **Checks → portability** workflow run or build images from the PR branch. For a published version, use the documentation at its release tag. [V3 pull request](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30) · [Releases](https://github.com/DF-wu/CapsWriter-Offline-Container/releases)

## Path A: Windows desktop

1. **Choose your server.** If you already have a reachable server, extract `CapsWriter-Offline-Client-windows-x86_64.zip`. To run recognition on this Windows PC, extract the full `CapsWriter-Offline-windows-x86_64.zip`, install the Qwen model and llama.cpp DLLs, then run `start_server.exe` and wait for the model to load. [Model downloads and PowerShell setup](desktop-portability.md#prepare-a-downloaded-windows-package)
2. **Try a recording.** Run `start_client.exe`. In **連線** (Connection), enter the server host and WebSocket port. The local defaults are `127.0.0.1` and `6016`. For mixed Mandarin and English, leave **辨識語言** (Recognition language) at `auto`. Select your microphone under **錄音與快捷鍵** (Recording and shortcuts). Open **試講與檢查 → 開始試講（4 秒）** (Practice and check → Start practice), then say “請打開我的 terminal”. A transcript in **試講結果** (Practice result) confirms that the selected microphone and server worked together.
3. **Dictate into an application.** Select **儲存並啟動** (Save and launch). Click in a text editor, hold the dictation key shown in settings (CapsLock by default), speak, and release. Look for the text in that window. Use **設定** (Settings) in the system tray to return to practice later.

| If this happens | What to try |
|---|---|
| No level on the microphone meter | Select **只測麥克風** (Test microphone only). Enable **只測麥克風時在本機回放** to hear the four-second local sample. After reconnecting a USB microphone, open **錄音與快捷鍵 → 重新整理麥克風** and select it again. |
| Input levels move but practice cannot connect | Check the host and port in **連線**, then select **測試 Server 連線**. Docker publishes to loopback by default. A desktop client on another machine needs a reachable endpoint. [Deployment](deployment.md) |
| You switched windows before the result appeared | Open **最近逐字稿** (Recent transcripts) from the tray. Choose the take, check its original and delivery status, edit the copy text, then select **複製內容** (Copy). The list holds the ten most recent dictations in this client session. |

For hotwords, shortcuts, recording retention, and subtitle export, see the [usage guide](usage.md). When upgrading an existing desktop installation, see [user configuration](user-config.md).

## Path B: Linux X11 desktop

From a source checkout with client and server dependencies installed, open two terminals in the same logged-in X11 session. For recognition on this machine, start the server in the first terminal:

```bash
CAPSWRITER_SERVER_ADDR=127.0.0.1 python start_server_universal.py
```

In the second terminal run `python start_client.py`. If you already have a server, start the client and enter its address. X11 supports keyboard shortcuts and common mouse side buttons. Other applications also receive the shortcut key. On Wayland or headless machines, use a Web, CLI, or TUI client with the HTTP API. [Linux X11 shortcuts and dependencies](desktop-portability.md#linux-x11-hotkeys)

## Path C: Linux container server

Use a Linux `amd64` host with Git, Docker Engine, the Compose plugin, and storage for the model. Get the V3 preview branch in a new directory. These commands create missing configuration files:

```bash
git clone --branch feat/v3-dictation-reliability https://github.com/DF-wu/CapsWriter-Offline-Container.git
cd CapsWriter-Offline-Container
test -e .env || cp .env.example .env
test -e hot-server.txt || cp hot-server.example.txt hot-server.txt
```

**Choose the image to deploy before starting the service.**

| Recognition setup | Build and configuration |
|---|---|
| V3 default Qwen | From the project root run `docker build -f docker/server/Dockerfile -t capswriter-server:v3-local .` and set `CAPSWRITER_SERVER_IMAGE=capswriter-server:v3-local` in `.env`. The default Compose file works on a CPU host. |
| V3 Musci Q8_0 on NVIDIA | Build the base image above, then follow the guide to build its CUDA variant, enable NVIDIA device access, and select the `cuda` backend. Set `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300` to free model memory after five idle minutes. The default `0` keeps it resident. [Complete Musci CUDA setup](qwen-gguf-override.md#run-musci-on-nvidia) |
| Published release | Use the Compose file and `.env.example` from the selected release with its published images. [Version guide](versioning.md) |

For a browser or CLI client, configure HTTP in the next section before starting the service:

```bash
docker compose up -d capswriter-server
docker compose ps
docker compose logs --tail=50 capswriter-server
```

The first start downloads the selected model. Once `docker compose ps` reports `healthy`, you can send audio. Restarts reuse verified weights. Changing models replaces the weights in the volume and requires a download for the new selection. [Switch models or start offline](deployment.md#model-persistence-and-bootstrap-locking) · [GPU and network deployment](../compose.md)

## Connect a client

Desktop clients use WebSocket on `6016`. The Web Console, CLI, TUI, and SDK use HTTP on `6017`. If someone else operates the server, use the API address and key they supply. For your own deployment, edit these values in the server's `.env`, replacing the example key with a random key of your own. This example allows a browser and CLI running on the Docker host:

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_KEY=replace-with-a-long-random-token
CAPSWRITER_HTTP_API_CORS_ORIGINS=http://127.0.0.1:8080
CAPSWRITER_WEB_API_BASE=http://127.0.0.1:6017
```

Apply the settings with `docker compose up -d capswriter-server`. After startup, `curl -fsS http://127.0.0.1:6017/ready` should succeed. This means the service can accept work. With idle unloading enabled, the next audio request reloads the model.

### Use a browser

To test the V3 Web Console, set `CAPSWRITER_WEB_IMAGE=capswriter-web:v3-local` in `.env`. From the project root, build and start it:

```bash
docker compose --profile web build capswriter-web
docker compose --profile web up -d capswriter-web
```

Open `http://127.0.0.1:8080`, enter the API key, select a short audio file, and start transcription. Edit the resulting text and select **TXT** to download your draft. Select **原始檔** (Original) for the original JSON response or the original SRT/VTT subtitles with timing. [Web controls and browser recording](web-console.md)

## First successful transcription

For the CLI, run the following in Bash from the project root on a client with Python 3.10–3.12. Put a short recording named `sample.wav` in that directory. Enter the same key you configured on the server:

```bash
export CAPSWRITER_API_BASE=http://127.0.0.1:6017
read -rs -p 'API key: ' CAPSWRITER_HTTP_API_KEY
echo
export CAPSWRITER_HTTP_API_KEY
python client/cli/capswriter_cli.py transcribe sample.wav --format text
```

The terminal prints the transcript. Omit `--language` for automatic detection of mixed Mandarin and English. The CLI also supports batch output, key files, and remote endpoints. [CLI guide](cli-client.md) · [TUI keyboard workflow](tui.md) · [OpenAI SDK examples](openai-api.md)

![TUI workbench showing service diagnostics above the audio file and transcript panels](../assets/tui-workbench.svg)

## Next steps

- **Daily use and troubleshooting** · [Settings and usage](usage.md) · [Troubleshooting](troubleshooting.md)
- **Operations and upgrades** · [Deployment](deployment.md) · [Support and security](support-security.md) · [Release notes](release-notes.md)
- **Development and verification** · [V3 acceptance scenarios](v3-readiness.md) · [Verify the checkout](../verification.md) · [Windows packaging](desktop-portability.md#windows-package-and-http-api)
