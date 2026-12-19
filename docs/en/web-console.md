# Web Console client

> [Documentation home](README.md) · [繁體中文](../zh-TW/web-console.md) · [Server and client roles](server-and-clients.md)

With the v4 HTTP API enabled, open `http://127.0.0.1:6017/` and enter your API key to inspect status, recent events and test transcription. Enable `CAPSWRITER_SETTINGS_ENABLE=true` to manage settings. The server runs recognition. The following steps cover an optional separate frontend on 8080. Same-origin deployments can skip that service and its CORS settings.

![CapsWriter Web Console data flow from browser input through the HTTP API to the local ASR worker](../assets/web-console-architecture.svg)

## Responsibilities

| Web Console owns | ASR server owns |
|---|---|
| Microphone/file selection, playback, UI state, history, downloads | Model download/load, FFmpeg decode, inference, hotwords, readiness |
| Browser-local Web Speech TTS | Speech-to-text result generation |
| API root/key entered in page memory | Authentication validation, request limits, queue/deadline |

Browser TTS is local browser/OS functionality. It is not a server TTS endpoint.

## 1. Prepare the server

Enable HTTP and configure an explicit browser origin:

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_KEY=replace-with-a-long-random-token
CAPSWRITER_HTTP_API_PUBLISH_HOST=127.0.0.1
CAPSWRITER_HTTP_API_PORT=6017
CAPSWRITER_HTTP_API_CORS_ORIGINS=http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:5173,http://localhost:5173
```

Ports `8080` and `5173` are the production-container and Vite-development
origins respectively. Remove origins you do not use.

The HTTP port mapping is already in the single `docker-compose.yml`; enable the
API, recreate the server and verify readiness:

```bash
docker compose up -d --force-recreate capswriter-server
curl http://127.0.0.1:6017/health
curl http://127.0.0.1:6017/ready
```

## 2. Run the production Web client

Start the optional Web image on loopback using the same Compose file:

```bash
docker compose --profile web up -d capswriter-web
curl http://127.0.0.1:8080/health
```

Open `http://127.0.0.1:8080`, confirm the API root is
`http://127.0.0.1:6017`, and enter the server token in the masked key field.

After proofreading a transcript, choose **TXT** to download the editor contents as UTF-8. Clearing the editor produces an empty file. Choose **原始檔** for the original JSON or subtitle timestamps. These controls also work on a transcript opened from history. Download edits before switching records, since edits are local to the current view.

`CAPSWRITER_WEB_API_KEY` is written to public `/config.js`. Prefer leaving it
empty. A deployment that deliberately publishes a default key must also set
`CAPSWRITER_WEB_ALLOW_PUBLIC_API_KEY=true` and accept that every browser able to
load the page can read it.

## Development

```bash
cd client/web
npm ci --no-audit --no-fund
npm run dev
```

Open `http://127.0.0.1:5173`, set the API root to
`http://127.0.0.1:6017`, and enter the Server token. If `5173` was not already
in the Server CORS allowlist, add the exact origin and recreate the Server
before testing.

For UI-only work without a model server, run `npm run mock-api` in another
terminal. It returns fixed data and is not evidence of real transcription.

Verification:

```bash
npm run verify
npm run browser-smoke
```

## Browser security and privacy

- Microphone capture requires localhost or HTTPS plus browser/OS permission.
- `localhost` and `127.0.0.1` are different CORS origins; allow the exact one
  used by the page.
- Manually entered API keys remain in page memory and are not saved in history.
- Settings and up to 20 plaintext transcript/raw history records use
  `localStorage`; clear site data on shared machines.
- Downloads sanitize path separators, control characters, and reserved names.
- Diagnostic and transcription fetches reject redirects so private audio and
  Bearer keys are not resent to another origin.

## Common failures

| Symptom | Check |
|---|---|
| Web page loads but diagnostics fail | Server HTTP `6017`, API root, key, and `/ready` |
| CORS error | Exact page origin in `CAPSWRITER_HTTP_API_CORS_ORIGINS` |
| Microphone unavailable | Localhost/HTTPS, browser permission, OS permission |
| TTS silent | Browser/OS voice availability and autoplay/audio policy |
| `413` upload rejection | Server `max_upload_mb` and selected file size |

For network exposure, runtime variables, upgrades, and rollback, continue with
[Deployment](deployment.md#web-console-profile) and
[Support and security](support-security.md).
