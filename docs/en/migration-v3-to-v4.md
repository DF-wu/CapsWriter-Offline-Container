# Migrate from v3 to v4

[Documentation](README.md) · [繁體中文](../zh-TW/migration-v3-to-v4.md) · [v4 development log](../V4.md)

This guide starts from v3.0.1. Keep an intact v3 installation and its data until v4 passes a transcription on your hardware. If you are on v2, start with [Migrate from v2 to v3](migration-v2-to-v3.md).

## Changes to account for

| Area | Migration action |
| --- | --- |
| Windows client | On first run, v4 migrates legacy Python overrides, hotwords, replacement rules, LLM roles, and v1 JSON into one v2 `client-settings.json`. Existing v1 JSON fields take priority. Edit the resulting profile in Control Center. |
| Live dictation and segment settings | For text during recording, enable live dictation preview in Control Center under Connection, save, restart the client, and open Recent Transcripts from the tray. If the client rejects custom mic or file segment settings, back up the profile and set `*_seg_duration` to `60` and `*_seg_overlap` to `4`, or reset the profile from Control Center. Each segment must be at least one second. Overlap must be shorter than the segment and at most eight seconds. Their sum can be at most 64 seconds. |
| Portable profiles | A JSON export can omit role API keys and the microphone. Importing an omitted microphone preserves the local choice. For the same role, provider, and configured API endpoint, an omitted key preserves the local key. Set `"api_key": ""` to clear it. Supply new credentials after moving a role to another provider or endpoint. |
| Web workbench | Open the Server HTTP root, normally `http://localhost:6017/`. Export important browser transcripts before switching origins, such as from a separate console on port `8080`. Serve remote browser recording over HTTPS. |
| HTTP API | Existing clients can use `whisper-1`. Full-GGUF deployments also advertise `capswriter-crispasr` for native long-file output. Its `diarized_json` format requires distinct left and right channels. Mono and dual-mono uploads receive HTTP 400. Use `json`, `text`, `srt`, or `vtt` for those recordings. |
| Musci model | `musci-q4_k` selects the Q4_K imatrix build. Prepare the updated weight before an offline migration. If you configured a v3 digest for this alias, clear `CAPSWRITER_QWEN_GGUF_SHA256` to use the updated pinned digest. Save custom `local` weights and their expected digest. |

## Optional Cohere Transcribe 2 migration

For standard Cohere WebSocket dictation, replace the preview with the latest text for each `task_id` and commit the full text once on `is_final=true`. The built-in client needs no settings changes. Set `CAPSWRITER_COHERE_FINAL_SECONDS` to an integer from 0 to 64 (default 15). Zero or audio beyond the threshold uses merged segments.

**Standard Transcribe 2 now defaults to Q6_K.** To keep an existing preview Q8_0 volume, especially offline, pin `CAPSWRITER_COHERE_QUANTIZATION=q8_0` before recreating the service. Missing and empty values select Q6_K. Back up the volume first. Switching removes the old managed weights before downloading the new file. Restore the backup or select the previous option and recreate online to roll back. Changing the final pass limit alone reuses verified weights.

Use the v4 Linux x86-64 server image, updated Compose file and [four settings](cohere-transcribe-2.md). CPU is the default. On NVIDIA hosts with Container Toolkit, `CAPSWRITER_COHERE_BACKEND=cuda` requests the GPU automatically. Remove manual GPU reservations for Cohere and clear forced CPU settings. Use lowercase model and backend names. We recommend Docker Compose v2.39.4 or newer. Run `docker compose config --services` first. If your deployment tool lacks `extends` or `!reset`, switch to a compatible Compose CLI. Musci still uses manual device mapping.

Run `docker compose up -d capswriter-server`. Select `auto` or a supported language, clear HTTP prompts and omit nonzero temperatures. With the HTTP API enabled, check the model on `/ready` and test dictation and a `whisper-1` upload. Restore the previous settings, image and volume to roll back.

## Language, prompts, and transcript history

- The client now enforces the server's 32-character WebSocket limit on `language`. If a profile exceeds it, back up the profile and set `overrides.language` in JSON or `language` in the legacy configuration to `auto` or a supported language code before restarting or importing. Multiline `context` values need no edits. The profile preserves the original; on the wire, line breaks and tabs become spaces and other disallowed control characters are removed.
- Web history keeps its existing browser storage format and 20-entry limit. If a result could not be saved, download the original and edited TXT before changing files or closing the tab. Check site storage permissions if clearing fails. Downloads no longer write history back to storage.

## Windows client

1. Exit the v3 client from the tray. Back up the installation, legacy `user/`, any customized `config_client.py`, `hot.txt`, `hot-rule.txt`, and `LLM/` under the install root, and any recordings or diaries. Back up the actual path of `CAPSWRITER_CLIENT_SETTINGS` or `%LOCALAPPDATA%\CapsWriter\client-settings.json`. If `CAPSWRITER_USER_DIR` is set, back up that directory. Keep backups with API keys private.
2. Extract the v4 client-only package into a new directory for a remote Server, or extract the full package for a Server on the same computer. In a new PowerShell session, set `$old` and `$new` to the folders containing the old and new executables.

```powershell
$old = 'D:\CapsWriter-v3'
$new = 'D:\CapsWriter-v4'
$oldDaily = if ($env:CAPSWRITER_CLIENT_SETTINGS) {
    $env:CAPSWRITER_CLIENT_SETTINGS
} else {
    Join-Path $env:LOCALAPPDATA 'CapsWriter\client-settings.json'
}
$oldUser = if ($env:CAPSWRITER_USER_DIR) { $env:CAPSWRITER_USER_DIR } else { Join-Path $old 'user' }
$env:CAPSWRITER_USER_DIR = Join-Path $new 'user'
$env:CAPSWRITER_CLIENT_SETTINGS = Join-Path $new 'client-settings-v4.json'
if ((Test-Path $env:CAPSWRITER_USER_DIR) -or (Test-Path $env:CAPSWRITER_CLIENT_SETTINGS)) {
    throw 'Choose a freshly extracted v4 folder.'
}
if (Test-Path $oldUser) {
    Copy-Item -LiteralPath $oldUser -Destination $env:CAPSWRITER_USER_DIR -Recurse -ErrorAction Stop
}
if (Test-Path $oldDaily) {
    Copy-Item -LiteralPath $oldDaily -Destination $env:CAPSWRITER_CLIENT_SETTINGS -ErrorAction Stop
}
Set-Location -LiteralPath $new
.\start_client.exe --artifact-self-check
if ($LASTEXITCODE -ne 0) { throw 'Check the extracted v4 package.' }
.\start_client.exe --settings
```

3. Review and save the settings. Confirm the file has `"version": 2` and `"overrides"`. To import settings previously edited in the old program root, run `.\start_client.exe --import-config $old` with the trial destination still set. This replaces the trial profile. Follow it with `.\start_client.exe --import-config $oldDaily` if the old daily JSON exists. Directory import reads `$old\user`. For externally stored overrides, copy them into `user/` under a private copy of the trusted old installation or enter them in Control Center.
4. Run the four-second microphone test, then use a global shortcut to dictate into an editor. Check output, clipboard recovery, hotwords, diarization or subtitle flow if used, and recording and diary retention. For cross-machine transfer, import the portable JSON on the destination, check its microphone and roles, then save.
5. Exit v4 before cutover. Save the original v1 JSON, then copy the verified v2 profile into the path you normally use or point your launcher at the trial copy. If Windows sign-in startup is enabled, save that option from the v4 Control Center so Windows launches the v4 executable.

For a native Server on Windows, keep a backup of `user/config_server.py`, the Server JSON, model files, and runtime libraries. Point `CAPSWRITER_SETTINGS_PATH` at a copy of the Server JSON for the trial. Start the new Server from the extracted v4 directory, then verify its ports and transcription before switching the client. [Windows packages and native runtime](desktop-portability.md)

### Roll back Windows

Exit the v4 client and any native Server. Save the v4 profile and new recordings separately. Restore the original v1 JSON to its former path. If v3 had no JSON, move the v4 JSON out of the original path. Restore any Server JSON and custom paths that changed. Start the preserved v3 executables and reapply sign-in startup from v3 if needed.

## Native Intel Mac server

Keep the existing V3 checkout and its local state for rollback. Build V4 in a separate checkout on a qualifying Intel Ventura host. Fetch the same Musci checkpoint with the V4 launcher and run its WebSocket verification for your backend. Stop V3 before serving V4 on the same port. To roll back, stop V4 and restart the preserved V3 server. [Native Intel Mac setup and verification](macos-intel-server.md)

## Docker, Compose, and Portainer

1. Record the v3 Compose project name, image digest, enabled profiles, proxy routes, GPU mappings, published ports, and actual mount paths. With Portainer, export the Stack configuration and its environment variables.
2. Let active requests complete and stop v3. Save the Compose files, `.env`, mounted key files, and the contents backing `/app/settings`, `/app/models`, `/app/logs`, and `/app/hot-server.txt`. You can copy from the stopped container with `docker cp "$container:/app/settings/." "$backup/settings/"` after making the destination. Save weights supplied through custom mounts as well.
3. Deploy the approved v4 Compose and image. Keep the same project name if you intend to reuse the named volumes. For a parallel trial, select a separate project, new host ports, and copied data. Keep the GPU mapping and model settings, account for the Q4_K imatrix update, and start the service with `docker compose up -d capswriter-server` from the selected project or update the Portainer Stack.
4. To use the integrated workbench, set `CAPSWRITER_HTTP_API_ENABLE=true` and configure `CAPSWRITER_HTTP_API_KEY` or its key file. To manage settings in the browser, also set `CAPSWRITER_SETTINGS_ENABLE=true`. Explicitly leave the corresponding Compose environment field empty for each value the workbench manages. Keep any existing Server settings volume. Point the reverse proxy at the Server HTTP port and allow the configured upload size and deadline.
5. To run native long files independently of dictation, set `CAPSWRITER_CRISPASR_ISOLATE_LONG_FILES=true` and recreate the Server container. This option defaults to off. It loads a second copy of the selected full GGUF model on the first long-file request, so measure available RAM or VRAM. Additional simultaneous native uploads receive `429`. Keep at least two HTTP admission slots if `whisper-1` uploads must run in parallel. A 60-minute stereo WAV uses about 220 MiB of temporary disk in addition to the multipart upload.
6. Check `/health`, `/ready`, and the authenticated `/v1/models` before switching traffic. Verify a real WebSocket dictation, an ordinary `whisper-1` upload, and native subtitles and stereo labels if enabled. Confirm the workbench connects and can save a reversible setting. Restart, verify it took effect, and restore the original value. Export desired history from the old Web origin, then switch the proxy and links.

### Roll back the Server

Save the v4 state and logs, then stop v4. Restore the previous Compose, environment, image digest, mounted files and volume contents, model weights, and proxy rules. Start v3 and verify a short transcription before redirecting clients. Preserve the v4 records and recordings separately.
