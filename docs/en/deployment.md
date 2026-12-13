# Deployment guide

> [Documentation home](README.md) · [繁體中文](../zh-TW/deployment.md) · [Troubleshooting](troubleshooting.md)

This guide separates desktop-local, Linux container, Web Console, and remote
client profiles. Choose the smallest network surface that meets the use case.

![Web Console deployment architecture from browser through runtime configuration and the bounded CapsWriter HTTP API](../assets/web-console-architecture.svg)

Text equivalent: a browser loads the static Web Console and its runtime
configuration, then calls the CapsWriter HTTP API directly for diagnostics and
transcription. The Web container does not proxy audio to the server. CORS,
authentication, publish addresses, and HTTPS therefore belong to the browser →
API boundary.

## Deployment profiles

| Profile | Server process | Client | Network recommendation |
|---|---|---|---|
| Windows desktop-local | `start_server_universal.py` or packaged server | Packaged/upstream desktop client | Keep WebSocket and optional HTTP API on loopback unless another local user needs access |
| Linux X11 desktop-local | `start_server_universal.py` | Source desktop client | X11 session only; keep service loopback-local |
| [Native Intel Ventura](macos-intel-server.md) | `/bin/bash scripts/macos-intel.sh serve --backend cpu` | Local CapsWriter WebSocket client | IPv4 loopback with headless V4 Musci on CPU or eligible Radeon |
| Linux container (`linux/amd64`) | `docker-compose.yml` | Desktop, CLI, TUI, SDK | Default loopback publishing; use a key and trusted network/TLS when remote |
| Server + Web Console | `docker-compose.yml` + `web` profile | Modern browser | Browser must reach API directly; configure exact CORS origins and secure-context microphone access |
| Headless automation | Source/container server | CLI or SDK | Prefer key files, bounded timeouts, readiness checks, and a service supervisor |

## Linux container profile

The published server image, locked native Python wheels, CUDA base, and
downloaded llama runtime target `linux/amd64`. ARM64 is not release-gated and
is not currently a supported server-image architecture.

Create deployment-local files:

```bash
cp .env.example .env
cp hot-server.example.txt hot-server.txt
```

Use the configured image, or build the current checkout explicitly:

```bash
docker build -f docker/server/Dockerfile -t capswriter-server:local .
CAPSWRITER_SERVER_IMAGE=capswriter-server:local \
  docker compose up -d capswriter-server
```

Without `CAPSWRITER_SERVER_IMAGE`, Compose uses the image reference declared in
`docker-compose.yml`. Pin an immutable image digest for controlled production
rollouts rather than relying on a moving channel tag.

Core settings:

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_INFERENCE_HARDWARE=auto
CAPSWRITER_BACKEND_PROBE_TIMEOUT=300
CAPSWRITER_SERVER_PUBLISH_HOST=127.0.0.1
CAPSWRITER_SERVER_PORT=6016
CAPSWRITER_SERVER_MAX_WEBSOCKET_CONNECTIONS=8
CAPSWRITER_SERVER_MAX_WEBSOCKET_TASK_SECONDS=3600
```

Only **one `docker-compose.yml`** is used. Its default has no GPU device
reservation and works on CPU-only hosts. Uncomment the same file's **NVIDIA**
block for NVIDIA, or **DRI** block for Intel/AMD; leave the other block commented.
Docker checks devices before the entrypoint, so a missing device/runtime cannot
be repaired by application CPU fallback. See the [single-file guide](../compose.md).

For NVIDIA, `CAPSWRITER_GPU_DEVICE_COUNT=all` or a positive count controls the
reservation. Tesla P4 can additionally opt into
`CAPSWRITER_TESLA_P4_OPTIMIZATION=true`; this flag does not grant GPU access.
For DRI, read the actual host GIDs:

```bash
stat -c '%n %g' /dev/dri/renderD* /dev/dri/card*
# Set CAPSWRITER_DRI_RENDER_GID and CAPSWRITER_DRI_VIDEO_GID in .env.
docker compose config --quiet
docker compose up -d --force-recreate capswriter-server
```

The image includes Mesa's Vulkan ICD; the host driver, device nodes and group
access are still required. Legacy CPU/Vulkan GPU failures require a verified
full-CPU fallback probe; selected P4 CUDA failures instead refuse startup.
Each probe uses `CAPSWRITER_BACKEND_PROBE_TIMEOUT` (default 300, range >0..1800).

### Release model memory while idle

For a shared GPU, set the number of idle seconds in the server's Compose `.env`. For example, this gives other applications access to model memory after five minutes without transcription work.

```dotenv
CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=300
```

Recreate the service with `docker compose up -d --force-recreate capswriter-server`. Use `0` (the default) to keep the model resident. The server loads the model at startup to verify that it works. When the idle interval expires, the worker releases its model resources. The next audio request reloads the model from local storage and continues automatically, so allow extra time for that first result. HTTP readiness checks can continue while the model sleeps. Hotword and alignment resources are recreated as needed.

When running `start_server_universal.py` directly, use the same environment variable or set `ServerConfig.model_idle_unload_seconds` in `config_server.py`. The environment variable takes precedence. For mixed Mandarin and English on NVIDIA, keep automatic language detection enabled. [Musci Q8_0 CUDA deployment](qwen-gguf-override.md#run-musci-on-nvidia)

### Qwen prefill and audio length

See the [Qwen tuning guide](../qwen-tuning.md) and its English summary for batch,
micro-batch, context, VRAM and transcript tradeoffs. The current server submits
one full prefill: a too-small `N_BATCH` can abort longer inputs. `CHUNK_SIZE=80`
truncates a recognition call, rather than automatically splitting it. Alternative
ubatch/context combinations are trial settings, not measured P4 speedups.

### Model persistence and bootstrap locking

Base Compose stores `/app/models` in the `capswriter-server-models` named
volume. Each server keeps one set of managed ASR weights there. For example,
the official Qwen3-ASR set consists of two ONNX files and one GGUF. To switch
back to it, set these three entries in the server's `.env`, then run
`docker compose up -d --force-recreate capswriter-server`.

```dotenv
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=
CAPSWRITER_QWEN_GGUF_SHA256=
```

| At startup | What happens to the weights |
|---|---|
| The selected weights are installed and pass verification | The server reuses them without downloading model bytes. On an older volume it also removes any other managed ASR weights. |
| A different model or GGUF revision is selected | The server removes the previous managed weights before fetching the new ones. Returning to an evicted checkpoint downloads it again. A mirror specifying the same SHA-256 can reuse a verified local GGUF. |
| A download stops or fails its checksum | The server cannot serve the new model yet. Restore connectivity or correct the source and digest, then restart with the same selection. A partial download cannot become the active model. |

Official model ZIPs are removed after installation. The default
`CAPSWRITER_REMOVE_MODEL_ARCHIVES=false` keeps runtime archives such as llama.cpp.
Set it to `true` to remove the cached runtime archives too. Offline startup requires
both the verified weights and an available runtime. A recreated container can
restore llama.cpp from its cached runtime archive. For different model
selections running at the same time, give each server its own model volume.
Self-supplied GGUFs move to a separate persistent import volume when inactive.
[Local checkpoints](qwen-gguf-override.md#supply-another-checkpoint)

For operator-managed files, first grant the image user write access, then set
`CAPSWRITER_MODELS_SOURCE=./models` in `.env`:

```bash
image="$(docker compose config --images | sed -n '1p')"
uid="$(docker run --rm --entrypoint id "$image" -u appuser)"
gid="$(docker run --rm --entrypoint id "$image" -g appuser)"
mkdir -p models
sudo chown -R "$uid:$gid" models
CAPSWRITER_MODELS_SOURCE=./models docker compose up -d capswriter-server
```

During bootstrap, `appuser` must be able to create the lock, download,
staging, and readiness-marker files. Containers sharing model storage serialize
mutation through `/app/models/.capswriter-bootstrap.lock`; the bounded wait is
controlled by `CAPSWRITER_MODEL_BOOTSTRAP_LOCK_TIMEOUT` (default 1800 seconds,
valid range `> 0` through `86400`). The downloader rechecks readiness after
acquiring the lock. A read-only warm start requires a volume containing only
the selected verified weights, a ready runtime, and no pending cleanup or migration.
Use only volume drivers/filesystems with coherent POSIX advisory locking; do
not assume NFS/SMB semantics without validation.

Warm readiness is content-based, not an existence check. Schema-2
`.capswriter-model-ready.json` markers bind the selected archive identity and
SHA-256 to a size/SHA-256 manifest of every required model artifact. Schema-2
`.capswriter-llama-ready.json` markers similarly bind the selected CPU/Vulkan
runtime archive and hash every installed `.so` in each inference directory.
Startup re-hashes the files and requires an exact marker match, so same-size
corruption, a stale backend marker, a missing runtime marker, or a changed
library invalidates readiness and enters the locked repair/bootstrap path.

### Enable the HTTP API

The API remains off until explicitly enabled:

```dotenv
CAPSWRITER_HTTP_API_ENABLE=true
CAPSWRITER_HTTP_API_BIND=0.0.0.0
CAPSWRITER_HTTP_API_PUBLISH_HOST=127.0.0.1
CAPSWRITER_HTTP_API_PORT=6017
CAPSWRITER_HTTP_API_KEY_FILE=/run/secrets/capswriter-http.key
CAPSWRITER_HTTP_API_CORS_ORIGINS=
```

The key-file path must exist inside the container; add a read-only secret mount
in the same Compose file. Explicit `CAPSWRITER_HTTP_API_KEY` takes precedence
if both forms are configured.

The HTTP mapping is already present; enabling the API still requires its flag
and key, then recreation. Port 6017 is reserved even while the API is disabled.
Keep `CAPSWRITER_HTTP_API_PUBLISH_HOST=127.0.0.1` unless a remote
client genuinely needs direct access.

An enabled API bound inside the container to `0.0.0.0` is still host-loopback
only when the published host address remains `127.0.0.1`. These are separate
network boundaries.

### Readiness and operations

```bash
docker compose ps
docker compose logs --tail=200 capswriter-server
curl http://127.0.0.1:6017/health
curl http://127.0.0.1:6017/ready
```

- `/health` proves that the HTTP process responds.
- `/ready` checks router/model-worker/ffmpeg readiness and reports configured
  operational limits. Route production traffic only when it is ready.
- Compose health also checks the WebSocket server and, when HTTP is enabled,
  requires HTTP readiness.

First startup may remain in the health-check start period while models and
runtime libraries download. Inspect logs before treating that delay as a crash.

## Windows and source-server profile

Use [`start_server_universal.py`](../../start_server_universal.py) for desktop
source and Windows package paths. It preserves normal upstream server behavior
when the HTTP API is disabled; only validated `CAPSWRITER_HTTP_API_*` values are
applied when enabled.

Loopback example in PowerShell:

```powershell
$env:CAPSWRITER_HTTP_API_ENABLE = "true"
$env:CAPSWRITER_SERVER_ADDR = "127.0.0.1"
$env:CAPSWRITER_HTTP_API_BIND = "127.0.0.1"
$env:CAPSWRITER_HTTP_API_PORT = "6017"
$env:CAPSWRITER_HTTP_API_KEY = "replace-with-a-long-random-token"
python .\start_server_universal.py
```

The upstream desktop WebSocket default is `0.0.0.0`; the explicit
`CAPSWRITER_SERVER_ADDR` line is what makes this whole example loopback-only.
Omitting it preserves upstream behavior for compatibility.

For a packaged release, validate the same behavior through the packaged server
executable; do not assume a source run proves hidden imports or bundled native
libraries. See [desktop portability](desktop-portability.md).

## Web Console profile

Start the optional published Web image. For a local source build, first persist
`CAPSWRITER_WEB_IMAGE=capswriter-web:local` in `.env`, then run
`docker compose --profile web build capswriter-web` before the same `up` command:

```bash
CAPSWRITER_WEB_API_BASE=http://127.0.0.1:6017 \
  docker compose --profile web up -d capswriter-web
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/config.js
```

The default Web publish address is loopback. For a remote browser:

1. publish the Web service on a deliberate interface or reverse proxy;
2. set `CAPSWRITER_WEB_API_BASE` to an API URL reachable from the browser, not
   merely from the Web container;
3. add the exact Web origin to `CAPSWRITER_HTTP_API_CORS_ORIGINS`;
4. use HTTPS for non-loopback microphone access;
5. authenticate the API.

Do not inject a shared secret through `CAPSWRITER_WEB_API_KEY` unless every
person who can load `/config.js` is allowed to read it. The container refuses
that configuration unless `CAPSWRITER_WEB_ALLOW_PUBLIC_API_KEY=true`; entering a
token in the browser UI keeps it in page memory instead.

See the dedicated [Web Console client guide](web-console.md).

## Persistence and backup

| State | Location | Backup guidance |
|---|---|---|
| Active ASR weights and runtime cache | `capswriter-server-models` at `/app/models`, or the `CAPSWRITER_MODELS_SOURCE` bind source | Back up self-supplied weights. Downloaded models can be fetched again while their source is available. |
| Inactive local GGUF | `capswriter-server-model-imports` at `/app/model-imports` | Keep an independent backup of the original checkpoint. Removing this volume can delete the parked copy. |
| Downloaded llama runtime | Container writable layer | Recreated by verified bootstrap; do not treat it as persistent backup |
| Server hotwords | Read-only `./hot-server.txt` bind | Back up as configuration; review before moving between model types |
| Server logs | `capswriter-server-logs` named volume | Retain according to privacy/operations policy; transcript logging is off by default |
| `.env` and the single Compose file | Deployment host only | Back up securely; never commit keys or local paths |
| Web history/settings | Browser localStorage | The latest transcript/raw history is plaintext and potentially sensitive; per-browser, best effort, and not a server backup or encrypted-record system |
| TUI/CLI transcript output | User-selected filesystem path | Back up like any other user document |

Compose bind-mounts only the existing `./hot-server.txt` file read-only by
default and refuses to auto-create a missing source path. The model, import,
settings and log volumes survive container recreation, as does the
host hotword file, while `docker compose down -v` removes named volumes. With
`CAPSWRITER_MODELS_SOURCE=./models`, the directory becomes operator-managed
host state; switching sources does not migrate data.

## Remote access and TLS

CapsWriter does not terminate public TLS by itself. For traffic beyond a trusted
host, place a maintained reverse proxy or private overlay network in front of
the API, preserve request-size/time limits, and forward the Authorization
header. Do not weaken authentication merely because TLS exists.

Keep WebSocket and HTTP endpoints private unless they are both required. Use an
explicit CORS allowlist; CORS is a browser control, not an authentication
mechanism for non-browser clients.

## Upgrade and rollback

1. Read [release notes](release-notes.md) and [version policy](versioning.md).
2. Back up `.env`, hotwords, the single Compose file, and any irreplaceable model
   assets or logs.
3. Pin the candidate source commit or image digest.
4. Run the repository/image gate and a known-audio readiness/transcription test.
5. Recreate one instance and verify `/health`, `/ready`, `/v1/models`, and the
   required response formats.
6. Move clients gradually. Keep the previous image digest/source checkout and
   configuration available through the rollback window.

Rollback by restoring the previous immutable source/image plus its compatible
configuration. Do not `git reset --hard` a dirty deployment checkout, and do not
merge the isolated v1 and v2 product generations.

## Production checklist

- [ ] Correct platform/profile selected; unsupported Wayland hotkeys are not assumed.
- [ ] Immutable source or image reference recorded.
- [ ] API off when unused; otherwise authenticated and minimally published.
- [ ] `/health` and `/ready` both pass after restart.
- [ ] Startup logs show a passed configured backend probe, or a passed mandatory CPU fallback probe.
- [ ] Known audio succeeds with the required model/format.
- [ ] CORS contains only deliberate browser origins.
- [ ] No default Web key is exposed unintentionally.
- [ ] Models, hotwords, configuration, logs, and output have explicit retention policy.
- [ ] Rollback reference and operator steps are recorded.

For symptoms and status codes, continue to [troubleshooting](troubleshooting.md).
