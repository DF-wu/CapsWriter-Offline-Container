# Native Intel Mac server

[Documentation home](README.md) · [繁體中文](../zh-TW/macos-intel-server.md) · [Support matrix](support-security.md)

> [!IMPORTANT]
> **Supported V4 source profile.** Run the headless Musci server on Intel macOS Ventura over loopback WebSocket. Start with Q4_K imatrix and choose the setup for your hardware.

[Radeon setup](#radeon-setup) · [CPU setup](#cpu-setup) · [Start the server](#start-the-server) · [Troubleshooting](#troubleshooting)

## Eligibility

| Check | Requirement |
|---|---|
| Host | Intel x86_64, macOS Ventura 13.5 or later in the 13.x series, AVX2, FMA, F16C, and at least 16 GiB RAM |
| CPU mode | Meets the host requirements. A discrete GPU is optional. |
| Radeon mode | AMD Radeon Pro 560 or 560X with at least 4 GiB of GPU memory. The probe checks Vulkan 1.2 via MoltenVK, a compute queue, 16-bit storage, and a storage-buffer range of at least 2 GiB. |
| Build tools | Xcode 15.2 installed and ready to run. Set `DEVELOPER_DIR` for a nonstandard app location. |
| Disk | Allow 10 GiB free for tools, source, build output and both checkpoints. |

**Tested hardware.** Both backends passed on Ventura 13.7.8 with a Core i7-7820HQ, 16 GiB RAM, and a Radeon Pro 560 with 4 GiB of GPU memory. The probe also accepts a 560X that meets its requirements. The 560X and other eligible Intel CPU or Ventura versions still need hardware verification.

Open **System Information → Graphics/Displays** to check the Radeon model and GPU memory before building. The `devices` command below confirms which physical adapter the runtime can use. Choose CPU setup if your Mac meets the host requirements and you plan to run without Radeon acceleration.

This profile covers the headless Musci WebSocket server and local verification client. macOS desktop dictation, global shortcuts, Apple Silicon, Intel integrated-GPU acceleration, container GPU access and prebuilt Mac packages are outside this profile. [Linux container deployment](deployment.md)

## Build and verify

Open a terminal in a fresh V4 source checkout that includes this guide. Setup uses two parallel build jobs. The default Xcode path is `/Applications/Xcode.app/Contents/Developer`. To use another Xcode 15.2 installation, set `DEVELOPER_DIR` for the setup command.

### Radeon setup

If you have an eligible Radeon, start here. This path builds the Vulkan runtime, checks the adapter, downloads Q4_K imatrix, and verifies it over WebSocket. The first build can take several tens of minutes on a quad-core Mac.

```bash
/bin/bash scripts/macos-intel.sh setup vulkan
/bin/bash scripts/macos-intel.sh devices
/bin/bash scripts/macos-intel.sh model musci-q4_k
/bin/bash scripts/macos-intel.sh verify --backend vulkan --model musci-q4_k
```

`devices` lists the physical index and name of each eligible adapter. The launcher selects a single eligible adapter automatically. If it lists several, add `--device INDEX` to the `verify` and `serve` commands using the index of your chosen Radeon. CrispASR sees that selected adapter as `Vulkan0`.

On the tested Mac, the verification output included these lines.

```text
Physical Vulkan device 0 is AMD Radeon Pro 560.
Verified 15 single-device Radeon graphs and timed matrix multiplication.
All 2 test listeners are closed and the verification process group is stopped.
```

### CPU setup

Use this independent path for CPU inference.

```bash
/bin/bash scripts/macos-intel.sh setup cpu
/bin/bash scripts/macos-intel.sh model musci-q4_k
/bin/bash scripts/macos-intel.sh verify --backend cpu --model musci-q4_k
```

The CPU verification output includes the transcript and shutdown result.

```text
Verified 2.771 s of audio on cpu. Final transcript 'A bright red bicycle waits beside the station.'.
All 2 test listeners are closed and the verification process group is stopped.
```

Both checks use the locally available Samantha voice to generate a known sentence as 16 kHz mono PCM. They verify the final WebSocket transcript and duration, then shut down the temporary server. The Radeon check also verifies the selected adapter, scheduler splits, and timed GPU work. Keep the verification log for the hardware release gate.

## Start the server

**Radeon** waits for the selected adapter to initialize before accepting connections.

```bash
/bin/bash scripts/macos-intel.sh serve --backend vulkan --model musci-q4_k
```

**CPU** is available after CPU setup, including when Radeon verification fails.

```bash
/bin/bash scripts/macos-intel.sh serve --backend cpu --model musci-q4_k
```

Connect a local CapsWriter WebSocket client to `ws://127.0.0.1:6016`. Use `--port` to select a different loopback port. CapsWriter forwards audio to its CrispASR child, which runs Musci on the selected backend. CapsWriter returns the final transcript over the same WebSocket.

```mermaid
flowchart TD
  accTitle: Local Musci inference
  accDescr: CapsWriter receives WebSocket audio, sends it to CrispASR on CPU or Radeon, and returns the transcript to the client.
  Client["Local CapsWriter client"] -->|Audio| Server["CapsWriter WebSocket"]
  Server <-->|Loopback HTTP| Engine["CrispASR · Musci on CPU or Radeon"]
  Server -->|Final transcript| Client
```

## Choose a checkpoint

Q4_K imatrix is the default. To use Q8_0, fetch it below and repeat the `verify` command for your backend with `--model musci-q8_0`. Use the same option with `serve`.

```bash
/bin/bash scripts/macos-intel.sh model musci-q8_0
```

The shared Musci manifest pins both Hugging Face revisions. The launcher checks the selected local file before each start. [Model manifest](../../fork_server/qwen_override.py)

<details>
<summary>Checkpoint filenames, sizes and SHA-256 digests</summary>

**Q4_K imatrix** · `musci-asr-qwen-1019-q4_k-imatrix.gguf` · 1,607,208,832 bytes

```text
9c38a5780e71334c75063c0122afc493ab5617a81d692a4f69e3f1814b8d37cb
```

**Q8_0** · `musci-asr-qwen-1019-q8_0.gguf` · 2,506,723,200 bytes

```text
9ae6398b9c84765ca7f0df34ade7aae3dfc8fb05ae6dcdd24e4e83b3fc075971
```

</details>

## Reproducibility and isolation

| Component | Pin |
|---|---|
| Compiler and target | Xcode 15.2, x86_64 macOS 13.0 deployment target |
| Runtime | [CrispASR 0.8.59](https://github.com/CrispStrobe/CrispASR/commit/c7c452ce549859b03a99a17f300c39f36d64f638), pinned ggml and c2pa-audio snapshots |
| Graphics and shaders | MoltenVK 1.4.2 and shaderc v2025.5 source with pinned glslang and SPIR-V dependencies |
| Build and Python | CMake 3.31.10, Ninja 1.13.1, CPython 3.11.13, Intel Mac wheel hashes |

The Mach-O header declares a 13.0 deployment target. CrispASR uses Accelerate routines introduced in 13.3. For a build on the same Ventura Mac, Xcode 15.2 sets the minimum host version at 13.5. [Apple's Xcode requirements](https://developer.apple.com/support/xcode/)

Setup verifies archive hashes before extraction and uses the Mac-specific Python lock. Downloads, binaries, models, temporary files, logs and user data belong to `.capswriter-macos/` in the checkout. Git and root Docker build contexts exclude this directory. Keep the checkout at the build location because the native binaries use build-tree library paths. [Build recipe](../../scripts/macos-intel-build.sh) · [Python lock](../../requirements/server-macos-intel.lock)

The Radeon launcher enables CrispASR's explicit F32 attention path when it starts the child process. This keeps the tested encoder and decoder graphs on Vulkan with the same Musci weights. Use `verify` to check placement and timed kernels on your host.

The launcher uses a headless configuration and binds both CapsWriter and its authenticated CrispASR child to IPv4 loopback. V4 HTTP endpoints, the workbench, and isolated long-file inference are outside this profile. Other local processes can connect to the CapsWriter WebSocket, so use this profile on a trusted host. Setup and model fetch contact the pinned upstream sources. Serving uses the verified local files.

The worker owns the CrispASR runtime. If the worker exits abruptly, a supervisor stops and reaps CrispASR. Sending SIGTERM to `verify` stops its temporary server and checks its listeners before reporting interruption.

Stop a foreground server by pressing Control-C twice within one second, or send SIGTERM to its launcher process. To switch backends, stop the existing instance and run the chosen command again. To uninstall, stop all native instances and remove `.capswriter-macos/` from this checkout. That directory includes model files and verification logs.

## Troubleshooting

| Symptom | Action |
|---|---|
| Host check fails | Confirm the Ventura version, Intel architecture, CPU instructions and RAM. Use a supported server profile for a different OS or CPU. |
| Xcode check fails | Open the installed Xcode 15.2 once to complete its setup, then point `DEVELOPER_DIR` at its `Contents/Developer` directory. |
| No eligible adapter or no Vulkan startup confirmation | Run `devices`, check available graphics memory, and run the Radeon verification command. Select CPU explicitly for a CPU-only session. |
| SHA-256 or size check fails | Remove the named corrupt file under `.capswriter-macos/models/` or `downloads/`, then rerun the corresponding fetch or setup command. |
| Port already in use | Stop the previous process or set another `--port`. Keep the client URL in sync. |
| Segments land on CPU or the GPU runs out of memory | Run the hardware gate with Q4_K imatrix and inspect the scheduler output. Use CPU if the Radeon gate fails. |

## Hardware release gate

Run the CPU and Radeon verification commands above with both models from the candidate source checkout. Retain the source revision, bootstrap and portable contract results, CPU features and OS version, physical GPU name and index, model hashes, final transcript and shutdown result. For Radeon, retain the runtime confirmation, timed kernels and single-device scheduler splits. Add a representative longer file to performance claims. Record the built versus reused artifacts when qualifying a candidate. Release evidence must be sanitized before sharing.

### V4 qualification and V3 timing

On the tested Mac, V4 returned the expected final transcript with both checkpoints on CPU and Radeon. Both Radeon traces contained 15 single-device graphs and timed matrix multiplication. The test used the verified pinned runtimes and a 2.771-second synthetic fixture.

The table records the earlier V3 prototype. Each median uses three unprofiled V3 WebSocket requests on the same two synthetic Taiwanese Mandarin clips, with four default threads and one warm-up per launch. Radeon used explicit F32 attention. Scheduler tracing on the longer fixture recorded 94 Q4_K and 93 Q8_0 single-device Radeon graphs.

| Musci checkpoint | Audio | CPU | Radeon |
|---|---:|---:|---:|
| Q4_K imatrix | 15.39 s | 6.65 s | 5.71 s |
| Q4_K imatrix | 29.56 s | 12.85 s | 11.45 s |
| Q8_0 | 15.39 s | 9.89 s | 7.21 s |
| Q8_0 | 29.56 s | 18.36 s | 18.84 s |

Radeon and CPU gave the same normalized Q4_K transcripts on both clips. The longer Q8_0 Radeon result contained one character substitution compared with the reference. These figures cover two clips and describe that host and workload.
