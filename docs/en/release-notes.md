# Release notes and changelog

> [Documentation home](README.md) · [繁體中文](../zh-TW/release-notes.md) · [Getting started](getting-started.md)

## fork-v4.0.0 — Live dictation previews, portable settings and Cohere Transcribe 2

**Back up your Windows installation, server settings and model volume before upgrading.** Extract the new ZIP into a separate directory. [Migration and rollback](migration-v3-to-v4.md) · [Downloads and checksums](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v4.0.0) · [First installation](getting-started.md)

### Windows and dictation

- Choose the client ZIP for a remote server. For local recognition on Windows, use the full ZIP and install the model and runtime separately. Cohere runs on the Linux amd64 server with Windows as a client.
- Control Center puts connection, device, shortcut, hotword, replacement and LLM settings into a single `client-settings.json` v2 profile. Follow the migration guide to import custom files from a previous program directory. Exports can omit credentials and the local microphone.
- Enable live previews in Connection, save, restart and open Recent transcripts from the tray. WebSocket clients should replace the preview for the same `task_id` and commit only once on `is_final=true`. HTTP uploads still return one complete response.

### Server and Web console

Set `CAPSWRITER_HTTP_API_ENABLE=true` and a strong API key. Visit `http://127.0.0.1:6017/` to inspect status, recent events and the last hour of HTTP transcription metrics, or record, upload and export a test. In-memory statistics reset on restart. Enable `CAPSWRITER_SETTINGS_ENABLE=true` and leave the corresponding environment values blank for console-managed settings. The standalone frontend on 8080 remains optional. Download browser history before changing origins.

Continue using `whisper-1` for regular uploads. When listed by `/v1/models`, `capswriter-crispasr` adds native long-file processing, subtitles and speaker labels for recordings with distinct left and right channels. An isolated long-file worker needs additional RAM or VRAM. [Split deployment](../inference-service.md) requires a shared key.

### Standard Cohere Transcribe 2

Qwen3-ASR remains the default model. On Linux amd64 with an NVIDIA driver, NVIDIA Container Toolkit and recent Docker Compose, put these four settings in the v4 `.env` file.

```dotenv
CAPSWRITER_MODEL_TYPE=cohere-transcribe-2.0
CAPSWRITER_COHERE_QUANTIZATION=q6_k
CAPSWRITER_COHERE_BACKEND=cuda
CAPSWRITER_COHERE_FINAL_SECONDS=30
```

Keep hardware selection at `auto`. Run `docker compose up -d capswriter-server`. Compose reserves the GPU and the container downloads and verifies Q6_K (1.80 GB) and CrispASR v0.8.60. CUDA failures stop startup. Select `cpu` for CPU inference. The example allows a full final pass for up to 30 seconds of dictation. The default is 15. Longer recordings and a zero limit use merged segments without truncation. [Configuration and limitations](cohere-transcribe-2.md) · [Benchmarks](../reports/experiments/cohere-quant-20261218/README.md)

**Switching removes the previous managed weights before downloading the new file.** To reuse preview Q8_0 offline, pin `CAPSWRITER_COHERE_QUANTIZATION=q8_0` before the first recreation. Musci `musci-q4_k` now selects the imatrix checkpoint. Prepare the updated file or allow a download and clear a manually pinned old hash. To roll back, restore the v3 binaries, profile, Compose file, image and volumes, then test dictation.

## fork-v3.0.1 — NVIDIA server hotfix

The 3.0.0 standard server image exited before loading Musci on NVIDIA because CrispASR could not find its CUDA 12 libraries. The Linux amd64 server image now includes those libraries. To use Musci Q8_0, expose the GPU to the container and set `CAPSWRITER_MODEL_TYPE=qwen_asr`, `CAPSWRITER_QWEN_GGUF_SOURCE=musci-q8_0`, and `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`. Pull the updated image and recreate the server with its existing volumes. [Release downloads and image digests](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.1) · [Compose and Portainer setup](qwen-gguf-override.md#run-musci-on-nvidia) · [Issue #32](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/32)

## fork-v3.0.0 — stable release

V3 adds a four-second practice dictation, recovery from the Windows tray, and a choice of official or community Qwen3-ASR weights. **Before starting V3 against a V2 deployment, preserve the original program folder and model volume.** The V3 Docker server removes superseded managed weights when it prepares the selected model. [V2 → V3 migration and rollback](migration-v2-to-v3.md) · [Release downloads](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v3.0.0)

### Choose a download

| Where recognition runs | What to install |
|---|---|
| Another machine | `CapsWriter-Offline-Client-windows-x86_64.zip` on your Windows 10/11 x64 desktop. Enter the server's WebSocket host and port, normally `6016`. |
| This Windows PC | `CapsWriter-Offline-windows-x86_64.zip` contains the client and server. Install the selected model and the matching Windows runtime before starting the server. [Windows setup](desktop-portability.md#prepare-a-downloaded-windows-package) |
| A Linux server or NAS | Use the tagged Compose file and the `linux/amd64` server image digest listed in the release. The optional Web image serves the browser console. [Deployment](deployment.md) |

The release includes a source archive (`CapsWriter-Offline-source.zip`), `SHA256SUMS` and the test record (`VALIDATION.md`). In PowerShell, run `Get-FileHash .\CapsWriter-Offline-Client-windows-x86_64.zip -Algorithm SHA256` with your download’s filename and compare the result with its entry in `SHA256SUMS`. [First dictation](getting-started.md) · [V3 system architecture](architecture.md)

### Changes since fork-v2.2.0

- **Desktop dictation.** Test the microphone locally with optional playback, then try four seconds of speech against your server. Rapid key presses keep recordings separate. A disconnect or input overflow stops an incomplete take. On Windows, if focus moves before delivery, open **Recent transcripts** in the tray to review, edit and copy a result. It holds up to ten dictations per session. [Desktop acceptance scenarios](v3-readiness.md)
- **Settings and corrections.** The portable `user/` directory stores Python overrides, personal hotwords and LLM roles across upgrades. The tray opens the active hotword file. Phonetic corrections and custom replacement rules have independent switches. File transcription preserves an existing sibling `.txt` when TXT output is disabled. [User settings](user-config.md) · [Usage guide](usage.md)
- **Web and terminal clients.** The Web Console can download an edited UTF-8 TXT while retaining the original response, including subtitle timing or JSON. The bilingual TUI settings editor opens with **F2** and distinguishes running values, environment overrides and changes for the next restart. [Web Console](web-console.md) · [TUI](tui.md)
- **Recognition and evaluation.** The server avoids repeatedly copying accumulated audio, finalizes streams with an empty or short tail, and includes the tail in the reported duration. The evaluation tool compares engines on the same recordings and reports mixed-language accuracy, latency, missed speech and false activations on silence. [ASR evaluation](asr-benchmark.md)

### Model selection and upgrade

1. **Select a supported engine.** Official Qwen3-ASR is the default. For Docker, use `CAPSWRITER_MODEL_TYPE=qwen_asr` and leave `CAPSWRITER_QWEN_GGUF_SOURCE` and `CAPSWRITER_QWEN_GGUF_SHA256` empty. Fun-ASR-Nano uses `fun_asr_nano`. V3 retires SenseVoice and Paraformer. Update the V3 copy of any saved `model_type` as well as explicit overrides. For mixed Mandarin and English, use automatic detection on the desktop or omit the HTTP language hint. [Migration checks](migration-v2-to-v3.md)
2. **Separate V2 and V3 storage.** Use a new Windows folder and import loose V2 settings from the intact old installation. Give Docker a separate model volume. V3 keeps one set of managed ASR weights there, reuses verified matching bytes and parks an inactive user-supplied `custom.gguf` in the imports volume. A switch removes old weights before downloading the replacement. After an interrupted switch, restore connectivity and restart with the same selection. Offline startup needs the selected weights and runtime. [Storage and bootstrap](deployment.md)
3. **Choose GPU residency if needed.** The pinned Musci full-audio GGUF downloads are 1.49 GB (Q4_K) and 2.51 GB (Q8_0). On NVIDIA, build the Musci CUDA image from the tagged source, grant GPU access and set `CAPSWRITER_QWEN_GGUF_BACKEND=cuda`. The default `CAPSWRITER_MODEL_IDLE_UNLOAD_SECONDS=0` keeps the model resident. A positive value sets the idle interval in seconds. The next request reloads the model. [Musci CUDA and GPU configuration](qwen-gguf-override.md)

**Measured on Evergarden.** On an RTX 3080, Musci Q8_0 freed 3,796 MiB after the idle interval. For one 4.03-second Mandarin–English recording with automatic language detection, median request time was 0.20 seconds with the model resident and 1.45 seconds for the first request after unloading. A fresh container reached `/ready` in 3.80 seconds with the model and runtime already cached. A first-time download adds to startup time. [GPU measurements](../reports/evergarden-musci-q8-idle.json)

The migration rehearsal imported settings from all three V2 releases and verified file hashes after Docker rollback. The guide includes target-machine checks for the Windows microphone, tray and foreground text delivery. [Migration rehearsal](migration-v2-to-v3.md) · [Full comparison with V2.2](https://github.com/DF-wu/CapsWriter-Offline-Container/compare/fork-v2.2.0...fork-v3.0.0)

## fork-v2.2.0 — stable release

Published **2026-11-16**: [GitHub Release](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v2.2.0), tag target `90f9c66`.

**Breaking for Docker:** the eight Compose overlay/example files were replaced by a
single `docker-compose.yml` (PR #21). Migrate `-f` stacks using [Compose](../compose.md).

**Windows desktop:** optional start at login (per-user `Run` entry, toggled from the
settings window's Startup & system tab or the tray), a background `--autostart` launch
that keeps only the tray icon, *Save and restart client* in the tray-opened settings
window, a single settings window at a time, and tray/settings shortcuts to the log
folder. See [daily settings](../settings.md).

Adds an explicit `CAPSWRITER_TESLA_P4_OPTIMIZATION` flag, default `false`.
Disabled or absent retains the original CPU/Vulkan selection; enabled selects
the pinned b7798 / CUDA 11.8 / SM61 decoder and verifies actual Tesla P4 devices.
The original FP16 ONNX encoder and Q5_K_M GGUF weights remain unchanged.
CPU, low-VRAM and explicit CPU/Vulkan overrides take priority. CUDA startup
failures stop the service rather than silently serving with a CPU decoder.

Fork metadata becomes `2.2.0`; upstream remains v2.6 / `84912d5`, Python
3.10–3.12 and llama.cpp b7798. Builds/tests use disposable containers, with no
host compiler installation or clock/power changes. Publishing does not
redeploy existing services. See the [P4 guide](../tesla-p4.md),
[release checklist](../releases/fork-v2.2.0.md) and
[validation record](../releases/validation-fork-v2.2.0.md) for evidence and limits.

## fork-v2.1.0 — stable release

Published **2026-10-31**: [GitHub Release](https://github.com/DF-wu/CapsWriter-Offline-Container/releases/tag/fork-v2.1.0).
Added recorded shortcut chords, keypad/X11 autorepeat fixes, client instance
locking, tray Exit/Restart fixes, and optional NVIDIA pre-boost controls with
saved-setting validation, worker activity/idle handling and a separate permissions override. Boost remains
default-off and is independent of GPU inference and the 2.2 P4 runtime flag.
See [NVIDIA boost](../nvidia-boost.md) for privileges, support and recovery.
The [original preparation checklist](../releases/fork-v2.1.0.md) is historical;
its pending fields are not current 2.2 qualification results.

## fork-v2.0.0 — stable release

Release date: **2026-09-30**. This is the first stable fork v2 release and
supersedes `fork-v2.0.0-rc.1`. The tag points at the `master` commit that passed
CI, portability/Windows-package, server-image and Web-image workflows; the GitHub
Release attaches that commit's Windows ZIP, `SHA256SUMS` and image references.

### Highlights

- **Upstream synced through `84912d5`**: upstream v2.6 (GPU pre-boost, short-phrase
  punctuation, delayed Enter, tray Diary/Restart, ITN improvements) plus the later
  split-token text-loss fix, two-pass subtitle line breaking and sentence end times.
  The fork keeps Python 3.10–3.12 and the pinned llama.cpp b7798 ABI instead of
  upstream's Python 3.14/b10621 environment.
- **Daily settings UI**: a first-run/tray settings window for the Windows client
  (connection, microphone, shortcuts, output) and an opt-in, authenticated server
  settings page in the Web Console. See [daily settings](../settings.md).
- **Unified development commands**: `scripts/dev.py` sets up, runs, tests and builds
  in isolated environments; see [development](../development.md).
- **Subtitle fix**: for engines without native timestamps (such as Qwen3-ASR), HTTP
  `srt`/`vtt`/`verbose_json` segments now use the final formatted text, so English
  keeps its spaces and Chinese keeps punctuation and number formatting.
- **Reliability**: startup cancellation and tray shutdown wait for completion, the
  server terminates gracefully, redirected Windows console encoding errors no longer
  interrupt recognition, and concurrent settings edits no longer clobber each other.
- **Documentation**: rewritten READMEs, a new [illustrated usage guide](usage.md) and
  real Web/CLI/TUI captures.

### Changes to note

- Fork dependency locks moved to `requirements/` (for example
  `requirements-tui.lock` → `requirements/tui.lock`). Update custom install scripts;
  upstream's `requirements-client.txt` and `requirements-server.txt` stay at the root.
- Dated validation/review records moved to `docs/reports/`.
- Settings window and Web Console hints no longer suggest a specific host name.

### Evidence for this release

- GitHub Actions: CI, the portability matrix (Ubuntu 24.04/Windows 2022 × Python
  3.10/3.12), the Windows package job (hash-locked build, relocation, ZIP round trip,
  reparse-point rejection, `--artifact-self-check` for both EXEs) and server/Web image
  publication.
- A full local `verify_all` run: upstream divergence guard, documentation, CLI 63,
  HTTP API 178, Docker bootstrap 64, scripts 398 and Web 118 tests.
- Real model: Linux x86-64, Qwen3-ASR 1.7B on CPU (`cpu_only` preset) from the source
  runtime. `/health` and `/ready` returned ok; a known 5.6-second Chinese clip
  transcribed over HTTP as 開放時間：早上九點至下午五點。 and an English clip was
  correct in `text`, `srt`, `vtt` and `verbose_json`. The Web Console, CLI and TUI were
  driven against the same server for the screenshots. Earlier in-container WebSocket,
  HTTP and settings-lifecycle checks are in the
  [validation record](../reports/validation-20260919.md).

### Not covered by this release's evidence

These were not accepted on real hardware for this release; please confirm them in
your environment and report results:

- Windows physical microphone, global hotkeys, tray, foreground text insertion and
  model inference on Windows.
- NVIDIA/Vulkan/DirectML GPU inference and performance.
- Linux X11 desktop hotkeys.
- Upgrade/rollback rehearsal from rc.1 or fork v1.

## fork-v2.0.0-rc.1 — cross-platform release candidate

Release-candidate date: **2026-07-18**. `fork-v2.0.0-rc.1` is intended for
GitHub pre-release distribution, not the final `fork-v2.0.0` support claim. The
exact tagged `master` commit must pass CI, portability/Windows-package,
server-image, and Web-image workflows; earlier branch or baseline runs cannot
substitute. The GitHub pre-release records those exact run, artifact, checksum,
image-tag, and digest references. The real-device/model qualification listed
below remains required before a stable release.

This candidate's original maintenance policy limited v1 to focused backports.
Fork V1 is Legacy and receives no further security updates or releases.

## Release theme

This snapshot turns the former Linux-container-focused fork documentation into
an evidence-based Windows + Linux product surface while retaining the upstream
recognition engines:

- Windows desktop and package entrypoints remain supported and gain an optional
  validated HTTP API path.
- Linux desktop gains bounded X11 hotkey support with explicit Wayland/headless
  refusal and no unsafe selective-suppression claim.
- Linux container/server operation remains the primary headless deployment.
- Web, standard-library CLI, and hash-locked Textual TUI clients expose the
  local transcription service without replacing the desktop application.

## Added

### Desktop portability

- Universal server entrypoint that preserves upstream desktop defaults when
  the HTTP API is disabled and applies only validated HTTP environment settings
  when enabled.
- PyInstaller specification integration for the universal server and required
  server hidden imports in the Windows distribution.
- Platform-aware shortcut backend policy: native Windows behavior, bounded X11
  callbacks, and actionable Wayland/headless unavailability.
- Pinned Ubuntu 24.04 / Windows 2022, Python 3.10 / 3.12 portability matrix for
  portable desktop/package contracts and the no-GUI CLI.

### Server and API

- Linux Docker/Compose server path with model bootstrap, GPU preference, CPU
  fallback, bounded backend probing, persistent model/hotword/log locations,
  and readiness-aware health checking.
- Opt-in OpenAI-compatible `whisper-1` file transcription surface with health,
  readiness, models, five response formats, explicit capability errors,
  bounded multipart/decode/admission/deadline handling, and OpenAI-style error
  envelopes.
- Dedicated exact-pin API contract environment that fails on missing
  dependencies, empty discovery, failures, or skipped contract tests.

### Clients

- React/Vite Web Console with recording/upload, readiness-aware preflight,
  cancellable transcription, five formats, downloads, local browser TTS,
  runtime configuration, browser smoke, and static Nginx image.
- Standard-library no-GUI CLI for health/readiness/models, single/batch
  transcription, atomic output, portable filenames, local OS TTS, and zipapp
  packaging.
- Bilingual Textual TUI for diagnostics, file transcription, optional bounded
  microphone capture, cancellation, atomic save, and memory-only keys.
- Fully resolved SHA-256 TUI dependency lock consumed on Python 3.10 and 3.12,
  with a strict no-skip Pilot/unit verifier.

### Release, security, and documentation

- Root verification/cleanup orchestration, documentation link/accessibility
  checker, upstream-divergence guard, pinned workflow runners/actions, and
  guarded server/Web image publishing with provenance/SBOM requests.
- Safer defaults and bounded subprocess/network cleanup across Docker model
  downloads, ffmpeg helpers, GUI recording/file transcription, worker shutdown,
  GPU boost helpers, hotword Ollama calls, and GGUF metadata reads.
- Paired English/Traditional Chinese getting-started, deployment,
  troubleshooting, support/security, versioning, portability, API, TUI, and
  release documentation with accessible SVG diagrams and a real Textual capture.

## Changed behavior and compatibility notes

| Change | Operator/user impact |
|---|---|
| Root identity is Windows + Linux | Windows users stay in this fork's documented desktop/package path; Linux support is split into X11 desktop and headless/client profiles |
| HTTP API remains opt-in | Existing WebSocket/desktop behavior is not replaced merely by upgrading |
| Non-loopback enabled API requires auth | Set a key/key file, or use the explicit insecure override only on an isolated test network |
| API validates unknown/unsupported fields | Newer SDK fields cannot appear to work when the local engine ignored them |
| `/v1/audio/translations` is explicit `501` | Use transcription; no local translation claim is made |
| X11 forces shortcut suppression off | Listening remains available without risking a whole-keyboard/pointer grab |
| Wayland/headless desktop hotkeys fail clearly | Use X11 or Web/CLI/TUI/file paths |
| Web default key publication requires two settings | A configured key is not written to public `/config.js` accidentally |
| TUI core install uses a hash lock | Recreate the venv instead of mixing arbitrary global/user packages |
| Logs omit prompts/transcripts by default | Enable full transcript logging only with an explicit privacy/retention decision |

## Security fixes and hardening

- Request authentication and declared body size can be rejected before upload
  consumption; raw/file/decoded limits and bounded admission constrain work.
- Cancellation/timeouts close client streams, decoder processes, pending API
  routes, and TUI-owned temporary audio through bounded cleanup paths.
- Key-file support avoids persistent command-line tokens; UI keys are masked or
  held in memory according to each client contract.
- Container publishes loopback by default, drops capabilities, enables
  `no-new-privileges`, and excludes local secrets/models/archives from build
  context.
- Client/server errors bound untrusted response/log previews and redact a
  reflected configured secret.
- Dependency locks, full-SHA actions, read-only workflow permissions, release
  gates, and attestations improve supply-chain traceability.

See [support and security](support-security.md) for the complete boundary and
reporting path.

## Migration from the earlier Linux-container-only fork presentation

1. Keep the existing deployment stopped but recoverable. Back up `.env`,
   `hot-server.txt`, Compose overrides, key files, model/cache paths, and logs
   according to local policy.
2. Use a fresh v2 checkout or immutable image. Do not copy an old source tree
   over the new one.
3. Diff the current `.env.example`. The HTTP API is still disabled by default;
   enable it deliberately, set authentication, and uncomment the current
   Compose HTTP `ports:` mapping.
4. Confirm model and hardware selections. Use explicit CPU settings on hosts
   that should not request a GPU.
5. Validate `/health`, `/ready`, `/v1/models`, then one small known transcription
   in every required format.
6. Move one client at a time: desktop, CLI, TUI, SDK, then Web. Configure exact
   CORS origins for the browser.
7. Retain the previous source/image/configuration until the rollback window
   closes.

Users who want Windows desktop behavior should follow this fork's
[desktop portability guide](desktop-portability.md), not be redirected away
from the repository.

## Migration from fork v1

Fork v1 and v2 are separate product generations with divergent architecture and
Git history. Treat the migration as a parallel deployment:

1. back up v1 configuration and model assets;
2. deploy v2 on different ports;
3. run readiness/model/known-audio checks;
4. point one client at v2;
5. migrate gradually and keep v1 stopped but recoverable through rollback.

PR #5 completed the final V1 refresh. See the
[maintenance policy](versioning.md).

## Known limitations

- CI does not download every production model or prove recognition quality.
- Windows CI hash-installs, builds, relocates, ZIP-round-trips, inspects, and
  import-smokes both packaged EXEs. That exact ZIP keeps `models/` empty and
  excludes GGUF runtime DLLs and FFmpeg; follow the checksummed prerequisite
  procedure in the desktop guide. Each shipped artifact still needs real tray,
  shortcut, audio/FFmpeg, model/known-audio, hardware, and exit tests.
- Linux global shortcuts require X11; Wayland/headless desktop hotkeys are not
  supported. X11 cannot selectively suppress one key safely.
- GPU usability, memory, performance, and fallback depend on the target
  driver/device/model and require hardware evidence.
- Browser microphone requires loopback or HTTPS and user permission. Browser TTS
  depends on locally available browser/OS voices.
- TUI microphone support depends on optional platform-native
  `sounddevice`/PortAudio and a real input device; file mode remains available.
- The local API intentionally implements a bounded transcription subset, not
  streaming, diarization, translation, or every current OpenAI Audio feature.

## Pre-stable qualification listed at rc.1

- Green portable Ubuntu/Windows matrix and isolated API/TUI jobs.
- Root verification, documentation, cleanup, Web browser/image smoke, and
  supply-chain workflow source guards.
- Exact Windows package-job ZIP/digest plus real desktop/hardware checks when
  publishing binaries.
- Real X11 check when advertising Linux desktop shortcuts.
- Live readiness and known-audio results for advertised model/CPU/GPU profiles.
- Immutable image/source references, model/dependency provenance, SBOM and
  attestations where applicable.
- Upgrade/rollback rehearsal and final known-limit review.

## Changelog sources

- This page is the fork v2 delivery/portability/API/client changelog.
- [`docs/CHANGELOG.md`](../CHANGELOG.md) records upstream product and recognition
  history that this fork inherits.
- [`docs/state-of-fork.md`](../state-of-fork.md) is the detailed implementation
  and verification inventory for reviewers.
- Git tags and merge history remain the authoritative record of what was
  actually released; an unreleased heading is not a release tag.

Start a fresh install with [getting started](getting-started.md), or plan an
upgrade with [deployment](deployment.md#upgrade-and-rollback).
