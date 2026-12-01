# Migrate CapsWriter from V2 to V3

[Documentation home](README.md) · [繁體中文](../zh-TW/migration-v2-to-v3.md) · [V3 architecture](architecture.md)

**Choose your path.** Windows users can try V3 in a second folder. Docker operators can keep the V2 deployment stopped while V3 uses its own volumes. Both paths preserve a working V2 installation until a real transcription succeeds on V3.

| Your starting point | What to carry forward |
|---|---|
| Windows client, remote server | Connection, microphone, shortcut, output settings, hotwords and LLM roles. Follow [Windows desktop](#windows-desktop). |
| Windows full package | Use the Windows steps for the client **and** prepare the selected weights and matching Windows runtime for the local server. |
| Docker / Compose / Portainer | Snapshot the running deployment's configuration and storage, select the engine, then use the [container cutover](#docker-and-portainer). |
| Web, CLI, TUI or SDK against someone else's server | Keep the endpoint and credentials supplied by the operator. Go directly to [acceptance checks](#acceptance-checks). |

**Version scope.** The source reference for V2.2 is `fork-v2.2.0` (`90f9c66`). V2.2 already uses one Compose file. V2.0 and V2.1 may use overlays for GPU, Web, model binds and settings. The V3 examples below target PR #30 at `48aa159`. Use Windows artifacts or images built from that revision to reproduce the guide. For a published release, use the artifacts, documentation and image digest for its tag. [V2.2 source](https://github.com/DF-wu/CapsWriter-Offline-Container/tree/fork-v2.2.0) · [V2.0 and V2.1 release notes](release-notes.md) · [V3 PR and Windows CI artifacts](https://github.com/DF-wu/CapsWriter-Offline-Container/pull/30)

Need to switch back now? [Windows rollback](#windows-rollback) · [Docker rollback](#docker-rollback)

## What changes at cutover

| Area | V3 behavior | Migration action |
|---|---|---|
| Recognition | Official Qwen3-ASR is the default. Fun-ASR-Nano is the other supported engine. | Keep `qwen_asr` or `fun_asr_nano`. Replace any saved `sensevoice` or `paraformer` value in environment, server JSON or native Python overrides. The V2.2 Docker downloader already targeted Qwen and Fun. |
| Model volume | Docker keeps one **managed ASR checkpoint**. Switching removes old weights before fetching the new ones. Official Qwen includes two ONNX files and one GGUF. | Give V3 a separate volume. Equivalent, verified weights can be reused. After an eviction, switching back needs the model source again. Preserve any private GGUF in your backup. |
| GPU and startup | Accelerator selection depends on the device mapping, model, image and backend. `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` keeps weights resident in memory. | Carry across the actual device mapping. An optional idle timeout releases memory and adds a reload to the next request. Warm offline startup requires verified weights **and** an available runtime. |
| Clients | Desktop dictation uses WebSocket. File transcription through Web/CLI/TUI/SDK uses the optional HTTP API. | Retain host, published ports and authentication. A successful short recording exercises more of the system than a connection check. |

## Windows desktop

1. Quit the V2 tray client and, for a full installation, its local server. Keep the original program folder and make a private backup. Include loose `config_*.py`, hotword and rule files, `LLM/`, any external `user/` location, local models, logs, and dated diary/audio folders. Preserve exported transcripts beside their source files. Record any custom `CAPSWRITER_CLIENT_SETTINGS` and `CAPSWRITER_SETTINGS_PATH` paths and back up their JSON files. LLM roles may contain credentials.
2. Extract a fresh V3 ZIP into a *different* directory. Choose `CapsWriter-Offline-Client-windows-x86_64.zip` when an existing server does the recognition. Choose `CapsWriter-Offline-windows-x86_64.zip` to run both programs locally. Use the extracted folder containing the EXEs.
3. Open a new PowerShell window. Adapt the first two paths below. An installation already using `user/` can copy that directory. For loose V2 settings, the importer compares the old program files to the V3 defaults. Review its report and carry over any settings flagged for manual conversion. The trial also gives V3 a separate daily settings JSON.

```powershell
$old = 'D:\CapsWriter-V2'
$new = 'D:\CapsWriter-V3'
$oldDaily = if ($env:CAPSWRITER_CLIENT_SETTINGS) { $env:CAPSWRITER_CLIENT_SETTINGS } else {
    Join-Path $env:LOCALAPPDATA 'CapsWriter\client-settings.json'
}
$oldUser = if ($env:CAPSWRITER_USER_DIR) { $env:CAPSWRITER_USER_DIR } else { Join-Path $old 'user' }
Set-Location $new
$env:CAPSWRITER_USER_DIR = Join-Path $new 'user'
if (Test-Path $env:CAPSWRITER_USER_DIR) { throw 'Choose a freshly extracted V3 folder.' }
if (Test-Path $oldUser) {
    Copy-Item -LiteralPath $oldUser -Destination $env:CAPSWRITER_USER_DIR -Recurse -ErrorAction Stop
} else {
    .\start_client.exe --import-config $old
    if ($LASTEXITCODE -ne 0) { throw 'Review the import report before starting V3.' }
}
$env:CAPSWRITER_CLIENT_SETTINGS = Join-Path $new 'client-settings-v3.json'
if (Test-Path $oldDaily) { Copy-Item -LiteralPath $oldDaily -Destination $env:CAPSWRITER_CLIENT_SETTINGS -ErrorAction Stop }
.\start_client.exe --artifact-self-check
```

4. For the full package, provision the selected local model under the new `models/` directory. Install the Windows runtime DLLs specified for this build. If your native server uses a custom settings JSON, point `CAPSWRITER_SETTINGS_PATH` in this PowerShell window to a private **copy**, then correct the model selection in that copy and in `user/config_server.py`. Run `.\start_server.exe --artifact-self-check` then start the server in a separate process with `Start-Process -FilePath (Join-Path $new 'start_server.exe') -WorkingDirectory $new`. Wait for the model to load. The client-only path skips these server steps. [Windows model and DLL installation](desktop-portability.md#prepare-a-downloaded-windows-package)
5. Launch `.\start_client.exe` from this window. Select the existing server and microphone. For mixed Mandarin and English, leave the desktop language at `auto`. Run the four-second practice recording, then dictate into an editor. Check shortcut, foreground delivery, hotwords, diary and recording retention against your V2 choices. [Desktop practice](getting-started.md) · [Diary and recording retention](usage.md)

**Keep V3.** Quit the client and back up the original daily settings file before promoting the tested JSON to the normal `$oldDaily` location. A fresh PowerShell window uses the normal paths again. If you use a custom `CAPSWRITER_USER_DIR` or server JSON path, update your launcher to use the V3 copy. For start at login, save that option from the V3 settings window and check that the registered target is the new executable. The Windows login entry belongs to the account and applies across installations. [Configuration precedence](user-config.md) · [Login settings](../settings.md)

### Windows rollback

Quit V3, close the trial PowerShell window and start the original EXEs from the V2 folder. During the trial its settings remain available at their original locations. If you promoted V3 settings or changed start at login, restore the saved daily JSON and the original launch target first. Retain any new diaries or recordings created in V3 separately.

## Docker and Portainer

### 1. Capture the V2 deployment

Use Bash on the Docker host. Keep this shell for the cutover and rollback. Start in the old Compose directory. Set the `v2` array below to your **actual** V2 invocation, including its project, profiles, ordered `-f` files and `--env-file` if used. For example, a V2.1 NVIDIA stack might use `v2=(docker compose -p capswriter -f docker-compose.yml -f docker-compose.gpu.yml)`. Verify the listed services before stopping them.

```bash
v2_dir=$PWD
v2=(docker compose)
v2_server=$("${v2[@]}" ps -q capswriter-server)
test -n "$v2_server" || { echo 'Select the running V2 project first.' >&2; exit 1; }
umask 077
backup=$(mktemp -d "$v2_dir/../capswriter-v2-backup.XXXXXX")
docker inspect --format '{{.Config.Image}} {{.Image}}' "$v2_server" > "$backup/server-image.txt"
docker inspect --format '{{range .Mounts}}{{println .Destination .Type .Source}}{{end}}' "$v2_server" > "$backup/mounts.txt"
"${v2[@]}" ps --services --status running > "$backup/running-services.txt"
cat "$backup/running-services.txt"
```

Save the V2 Compose files, private `.env`, hotwords, any mounted secret files, reverse-proxy configuration and the server/Web image IDs or immutable digests. Keep the existing V2 containers and images through validation. Record any external bind paths, GPU/device access, port exposure, CORS origins and enabled profiles. Budget room for the V2 data, its snapshot, the V3 copy and temporary model extraction. If downtime matters, build the V3 image before stopping V2.

During the maintenance window finish active transcriptions and stop the recorded services. This snapshot reads the mounts from the existing server container, including named volumes and bind mounts. Retain the backup under restricted permissions. An error here is a reason to restart V2 and correct the snapshot before proceeding.

```bash
set -o pipefail
mapfile -t v2_running < "$backup/running-services.txt"
(
  set -e
  "${v2[@]}" stop "${v2_running[@]}"
  mkdir "$backup/models" "$backup/logs"
  docker cp "$v2_server:/app/models/." "$backup/models/"
  docker cp "$v2_server:/app/logs/." "$backup/logs/"
  docker cp "$v2_server:/app/hot-server.txt" "$backup/hot-server.txt"
)
```

For a deployment with `/app/settings` mounted, also run the following. If V2 uses a different settings-file path, copy that file from its actual location. Preserve other custom mounts individually using your recorded mount list.

```bash
mkdir "$backup/settings"
docker cp "$v2_server:/app/settings/." "$backup/settings/"
```

### 2. Prepare a separate V3 project

Use an unused project name and a fresh directory. The example pins the PR's default server build. To use a published V3 build, substitute its pinned source and matching image.

```bash
v3_project=capswriter-v3-trial
cd ..
git clone --branch feat/v3-dictation-reliability https://github.com/DF-wu/CapsWriter-Offline-Container.git CapsWriter-V3
cd CapsWriter-V3
git checkout --detach 48aa159c70ab4e3fa9c47becedcaaa9dd2b3f666
cp .env.example .env
cp "$backup/hot-server.txt" hot-server.txt
docker build -f docker/server/Dockerfile -t capswriter-server:v3-48aa159 .
```

Edit the corresponding keys in the new `.env`. These values select official Qwen and a project-scoped named model volume. Keep `v3_project` different from the old project. Set an independent source for each custom bind or external volume. V3 creates separate settings, logs and `capswriter-server-model-imports` volumes by default.

```dotenv
CAPSWRITER_SERVER_IMAGE=capswriter-server:v3-48aa159
CAPSWRITER_MODELS_SOURCE=capswriter-server-models
CAPSWRITER_MODEL_TYPE=qwen_asr
CAPSWRITER_QWEN_GGUF_SOURCE=
CAPSWRITER_QWEN_GGUF_SHA256=
```

- **V2.0/2.1 overlays.** Transfer settings into the single V3 Compose file. Enable its NVIDIA or DRI block for the device you used, use the `web` profile for the browser UI, and reapply your access policy. For V2.2, compare its single Compose file against the V3 copy. [Compose and Portainer mapping](../compose.md)
- **NVIDIA.** Official Qwen and a full Musci GGUF use different runtimes. For Musci on NVIDIA, build its CUDA image, expose the GPU and set `CAPSWRITER_QWEN_GGUF_BACKEND=cuda` with the selected Musci source. The Tesla P4 SM61 option belongs to the split-model path. [Musci CUDA setup](qwen-gguf-override.md) · [Device options](deployment.md)
- **Existing clients.** Reapply the server bind/publish addresses and ports. HTTP defaults to disabled. If used, restore its API key or secret-file mount, CORS and Web API base. The browser needs a URL reachable from its own machine. Settings management requires a key. Keep it private. To run the preview Web console, build the matching Web image and select it in `.env`. [Web build and client connection](getting-started.md)
- **Portainer.** Keep the V2 stack definition and its variables. Deploy the V3 file under a new stack name with independent volumes, hotword bind and the original secrets supplied privately. Remove any old additional Compose paths from the V3 definition. Stop the original stack's services before reusing their ports. Validate on Docker Standalone. [Portainer details](../compose.md)

Create the server container, leaving it stopped while you check the actual mount sources against the V2 inventory. Both `/app/models` and `/app/settings` must point to independent storage. With a fresh V3 model volume, an online first start downloads the selected model. To reuse an existing installation, seed V3 from the snapshot.

```bash
v3=(docker compose -f docker-compose.yml -p "$v3_project")
"${v3[@]}" config --quiet
"${v3[@]}" create capswriter-server
v3_server=$("${v3[@]}" ps -aq capswriter-server)
v3_image=$(docker inspect --format '{{.Image}}' "$v3_server")
docker inspect --format '{{range .Mounts}}{{println .Destination .Type .Source}}{{end}}' "$v3_server"
docker run --rm --network none --volumes-from "$v3_server" --entrypoint test "$v3_image" -r /app/hot-server.txt
```

The last command must succeed as the image user. If it fails, grant that UID read access to the V3 hotword bind file and retry. Apply the same check to a mounted API key at its container path.

```bash
tar -C "$backup/models" -cf - . |
  docker run --rm -i --network none --volumes-from "$v3_server" --entrypoint tar "$v3_image" \
    --no-same-owner --no-overwrite-dir -xf - -C /app/models
```

If V2 had saved settings, copy **only** its configuration into a separate working directory. Change any retired `values.model_type` in the working copy to `qwen_asr` or `fun_asr_nano`. Keep its top-level `version` and the remaining fields. V3 validates saved values before applying environment overrides, including when settings editing is disabled. In Compose, an explicitly blank daily setting delegates that field to the JSON. A nonempty environment value takes precedence.

```bash
v3_seed=$(mktemp -d "$PWD/../capswriter-v3-settings.XXXXXX")
cp "$backup/settings/server-settings.json" "$v3_seed/server-settings.json"
```

After editing the working copy, load it into the new settings volume.

```bash
tar -C "$v3_seed" -cf - server-settings.json |
  docker run --rm -i --network none --volumes-from "$v3_server" --entrypoint tar "$v3_image" \
    --no-same-owner --no-overwrite-dir -xf - -C /app/settings
```

### 3. Start V3

```bash
"${v3[@]}" up -d capswriter-server
"${v3[@]}" ps
"${v3[@]}" logs --tail=80 capswriter-server
```

Allow time for model verification, a missing runtime or a fresh download. A legacy loose `Qwen3-ASR/custom.gguf` moves to the V3 imports volume when inactive. A different file already stored there with the same name needs manual resolution. Back up both copies first. A failed model switch may leave **zero** active weights. Correct connectivity, mount permissions or the model hash and retry `up -d` with the same selection. [Model storage and offline starts](deployment.md) · [Local GGUF migration](qwen-gguf-override.md)

## Acceptance checks

| Test | Expected result |
|---|---|
| Desktop WebSocket | The client connects to the intended host on the configured WebSocket port (default `6016`). Say “請打開我的 terminal” and release the shortcut. Verify both languages and the target editor. |
| HTTP clients, if enabled | On the HTTP port (default `6017`), `/ready` returns 200. A request to `POST /v1/audio/transcriptions` succeeds with `model=whisper-1` and the existing credential. Omit `language` for auto-detection. Verify both languages in the returned text. |
| Web, CLI or SDK output | Reuse a representative file with the response format your application expects. Verify text content or subtitle timing. In the V3 Web console, **TXT** exports the edited draft and **Original** exports the original response. |
| GPU and persistence | Check the selected engine and backend in startup logs and observe GPU activity during transcription if the deployment requires it. Repeat after a container restart. With idle unloading enabled, send another recording after the idle interval and verify the result. |

For HTTP, run the project's checker from the V3 checkout with a **non-sensitive** short recording of the practice sentence and your private key file. Substitute the reachable host, port and key path. The checker exercises multiple response formats. The expected English fragment is an automated check, and listening to the clip and reading both languages completes the comparison.

```bash
curl -fsS http://127.0.0.1:6017/ready
python check_http_api.py --host 127.0.0.1 --port 6017 --key-file /path/to/api-key \
  --audio mixed.wav --expect terminal
```

## Docker rollback

Stop V3 before reclaiming its ports or GPU. In the original Bash session, start the same V2 services from their preserved containers, with the original project name, Compose files, images and volumes. Run the same audio check against V2. For Portainer, stop the V3 services and restart the preserved V2 services in their original stack.

```bash
"${v3[@]}" --profile web stop
cd "$v2_dir"
"${v2[@]}" start "${v2_running[@]}"
"${v2[@]}" ps
```

If the original V2 containers were removed, recreate them from the recorded V2 Compose files and exact image digests. Reattach the original model/settings/log storage, hotword file and secrets. If original data was modified, restore the stopped V2 storage from the pre-upgrade snapshot first. Keep V3-only logs and settings separately if you need them. Volume removal with `down -v` would discard rollback data.

## Rehearsal record

On 2026-12-01, disposable Evergarden containers ran the V2.0, V2.1 and V2.2 loose desktop settings through the V3 importer, including hotwords, roles and repeat import. The V2.0, V2.1 and V2.2 settings loaders supplied the baseline for saved-model validation. A stopped-container backup and restore into new volumes as UID 1000 preserved hidden files. After editing the candidate and restarting the original container, all four V2 fixtures still matched their backup SHA-256. The rehearsal covered data and configuration. Repeat the physical Windows microphone, tray and foreground-delivery checks on the target PC. For separate real-weight bootstrap results, see the [verification record](../verification.md).

[Detailed architecture](architecture.md) · [Troubleshooting](troubleshooting.md) · [V3 acceptance scenarios](v3-readiness.md)
