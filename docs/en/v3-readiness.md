# CapsWriter V3 design and readiness

English · [繁體中文](../zh-TW/v3-readiness.md) · [V3 feature discussion #29](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/29)

V3 work starts with everyday dictation. Hold CapsLock or a configured shortcut, speak, then release. The client should deliver one transcript to the intended window or leave it available for explicit copying. The server should keep audio and work bounded while a recording, file, or network connection stalls. The discussion issue tracks implementation evidence and decisions for each iteration.

## Requirements and design

| Requirement | Design |
|---|---|
| Rapid shortcut changes must keep recordings separate. | Keep exclusive recorder ownership through the final send or cancellation cleanup. Associate audio callbacks with the recording active when the callback starts. Discard callbacks that arrive after that recording stops accepting audio. |
| Missing microphone samples must be visible as a capture failure. | Treat PortAudio input overflow and local queue overflow as incomplete audio. Abort transmission and clean up capture state so the next recording starts independently. |
| Dictation must respect where the user started it. | On Windows, capture the foreground window handle and process ID when recording starts. Recheck before automatic delivery and before any configured delayed Enter. Keep the transcript available through **Copy result** when automatic delivery is skipped or fails. |
| Simulated paste must respect a later clipboard write. | Route regular and LLM typing-path paste through the same text clipboard helper. Restore a readable snapshot only while the temporary text still owns the clipboard. Windows also checks its clipboard sequence number. |
| Long recordings and large frames must keep server work predictable. | Append PCM to a mutable buffer. Drop the consumed prefix after each segment and retain the overlap. Copy immutable audio snapshots into the worker queue and publish detached result snapshots across the process boundary. |
| A final marker must complete the transcript and report the audio duration. | Finalize once even when the tail is empty or too short for inference. Count received samples and overlap once. Reuse formatting for identical text variants and keep token timestamps paired with the finalized text. |

If Windows cannot identify the target window, the transcript remains available from the tray. The desktop guard identifies the top-level Windows window. A tab or input-field change inside that window can share the same identity. Treat simulated typing and paste as attempts to send input because the target application controls whether it accepts them. The clipboard helper handles content available through the text clipboard API.

An active recording uses the WebSocket it first wrote to. After a disconnect, the client reconnects automatically and new recordings can use the new connection. Windows Server settings acquire the file lock before processing concurrent writes.

The WebSocket client sends JSON/base64 PCM and receives the established result fields. File and HTTP clients use the existing duration and timestamp fields. Work that crosses into the inference process remains bounded by the server's ingress and queue limits. [Server architecture](../architecture.md)

## Acceptance and evidence

| Exercise | Pass condition | Evidence |
|---|---|---|
| Release and immediately press the same or a second shortcut while a send stalls. Repeat after cancellation and simulated input overflow. | Only one recorder drains the queue. Late audio is discarded, overflow clears the affected recording, and the next take starts cleanly. | Automated callback, queue, and recorder tests. Confirm separately with a real Windows microphone and both configured shortcuts. |
| Dictate into a Windows editor, switch to a different window before the result, then try again with a slow LLM role and delayed Enter. | The newly focused window receives no automatic text or Enter. The latest result can be copied from the tray. Keeping focus produces one result before a configured Enter. | Fake foreground and output tests, plus a Windows desktop run with a plain editor and a browser. |
| Paste with a readable clipboard snapshot, then change the clipboard externally before restoration. | An unchanged temporary clipboard is restored. An external clipboard write is preserved, including a repeated copy of the same text on Windows. | Clipboard sequence and content tests, plus a Windows clipboard run. |
| Send the same PCM in 50 ms chunks and in a larger frame. Include an exact segment boundary, overlap, an empty final marker, and a final tail shorter than 100 ms. | Queued audio bytes, segment offsets, order, and final flags match between chunkings where the segmentation contract is equivalent. One final result covers the whole audio duration with a coherent transcript and timestamps. | Synthetic WebSocket, worker, file, and HTTP contract tests. |
| Queue a partial result and continue processing while IPC serializes or dispatches it. | Earlier queued results preserve their text and timestamps. The next task and a still-connected peer remain independent. | Worker and result-dispatch regression tests. |

Run the automated checks from the repository root using the development profiles. For a readiness sign-off, attach the commit, commands, workloads and results to the discussion. Record Windows hardware, microphone and application results separately from automated tests. [Development workflow](../development.md) · [V3 feature discussion #29](https://github.com/DF-wu/CapsWriter-Offline-Container/issues/29)

### Desktop and container acceptance scenarios

| Scenario and setup | Action | Expected result and coverage |
|---|---|---|
| First-run settings with two endpoints whose handshakes finish out of order | Test A, edit the host to B, test B, then let A respond | The screen shows B and its result. A Tk test controls the completion order. |
| A saved USB microphone has been unplugged | Run the microphone check, refresh devices, select the available microphone and retry with local playback enabled | The dialog identifies the missing device. After selection the user can record, listen and stop. A Linux virtual output covers playback. Repeat on Windows for physical microphone and speaker acceptance. |
| Desktop client and two editable windows | Dictate in A, switch to B before completion, then dictate a second time. Reopen the first take from the tray, edit and copy it | B should receive no unexpected input. The first take remains selectable, manual paste matches the edits and the cleared list stays empty when reopened. Tests simulate focus and clipboard and exercise the panel on a virtual display. Repeat across actual Windows applications. |
| Empty Linux model volume and a local V3 image | Run `smoke_musci.sh` with a known phrase. The second container reuses the volume with networking disabled | Both runs pass readiness and return the phrase in all three HTTP formats. [Container test command](qwen-gguf-override.md#repeat-the-container-acceptance-test) |
| Official Qwen is installed | Select Musci, switch back to official Qwen, then restart each matching selection with networking disabled | Each switch removes the old managed weights before fetching the selected set. Each warm start reuses the verified set, with its runtime available locally. |
| A volume from an earlier release contains multiple managed checkpoints | Start with an already installed selection | Bootstrap removes the other managed weights and model archives without downloading the selected weights again. |
| Model volume contains an operator's `Qwen3-ASR/custom.gguf` | Select official Qwen, inspect both volumes, then switch back to `local` | While official Qwen is active, the custom file lives in the import volume. Selecting `local` restores its original bytes. |
| A switch is interrupted or the downloaded file has the wrong digest | Restore the connection or correct the source and digest, then restart | The failed download cannot become active. A successful retry installs the selected weights and supports an offline warm start with its runtime. |

Run `python -B -m unittest discover -s docker/server/tests` from the repository root in the test container. For the desktop cases, use a Linux environment with Tk, Xvfb and the lifecycle test dependencies. When repeating on Windows, record the shortcut, microphone, target applications and a short nonsensitive test phrase.

```sh
xvfb-run -a python -B -m unittest scripts.tests.test_client_settings scripts.tests.test_client_settings_ui scripts.tests.test_client_review scripts.tests.test_transcript_history
```

### Performance

A 64-second segment of 16 kHz mono float32 audio arrives as 1,280 blocks of 3,200 bytes at 50 ms cadence. Repeated immutable concatenation copies about 2.62 GB in total if every append copies the accumulated data. The segment itself is 4.096 MB. From the repository root, run `python -B -m scripts.benchmark_ws_buffer`. In the initial Windows run, the median of seven repetitions went from 651.20 ms to 8.28 ms for buffering 4,096,000 bytes with four seconds of overlap. This measures buffer operations in isolation. For additional tests, record elapsed time and peak memory for regular microphone frames and a large file frame that emits multiple segments. [Benchmark source](../../scripts/benchmark_ws_buffer.py)

Measure release-to-delivery on the desktop using one local monotonic clock. Report median and P95 for warm and cold runs by model, device and output mode. Record result-arrival and output intervals to distinguish server/transport delay from client delivery time. Pair any latency comparison with Chinese character error rate, English word error rate, mixed-script error rate, and a separate check for lost syllables at utterance and segment boundaries. [Common Voice zh-TW](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) · [ASCEND Mandarin-English](https://github.com/HLTCHKUST/ASCEND)

The TUI opens server settings with F2 and shows running and next-restart values. It handles environment overrides and concurrent edits. Compare model candidates on matched Taiwan Mandarin and Mandarin–English samples. [TUI guide](tui.md) · [ASR research](v3-asr-research.md) · [ASR benchmark](asr-benchmark.md)

## Design references and next experiments

The Windows setup uses one practice sentence as the first milestone. The same
page lets returning users isolate microphone problems or try an unsaved server
setting. A local microphone test can run before the server is available. Use
the tray to reopen settings after setup. A successful test shows the result in
the window. External-app focus and paste still need a separate desktop
exercise. [Getting started](getting-started.md#path-a-windows-desktop) ·
[Superwhisper Windows microphone check](https://superwhisper.com/changelog?platform=windows)

| Reference | Decision for CapsWriter |
|---|---|
| [Handy](https://github.com/cjpais/Handy) · [OpenWhispr transcript recovery](https://github.com/OpenWhispr/openwhispr/issues/2676) | Preserve a recoverable result through downstream delivery failure. Keep the existing CapsLock short-press meaning when testing any future toggle mode. |
| [Speech Note](https://github.com/mkiol/dsnote#extra-features) · [Nerd Dictation](https://github.com/ideasman42/nerd-dictation) · [VoiceInk](https://github.com/Beingpax/VoiceInk) | Evaluate explicit cancellation, independent copy and insertion actions, and opt-in per-app roles as separate desktop experiments. |
| [PortAudio callback guidance](https://portaudio.com/docs/v19-doxydocs/writing_a_callback.html) · [sounddevice callback flags](https://python-sounddevice.readthedocs.io/en/latest/api/misc.html#sounddevice.CallbackFlags.input_overflow) · [Windows clipboard sequence number](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getclipboardsequencenumber) | Keep audio callbacks short and associate hardware overflow with its capture. Observe clipboard ownership when restoring text. |
| [RealtimeSTT server](https://github.com/KoljaB/RealtimeSTT/blob/master/docs/fastapi-server.md) · [RealtimeSTT configuration](https://github.com/KoljaB/RealtimeSTT/blob/master/docs/configuration.md) · [Silero VAD](https://github.com/snakers4/silero-vad) · [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Add latency and queue measurements to guide tuning. In a separate VAD experiment, compare edge syllables with and without pre-roll and trailing padding. Keep manual release as the finalization signal. |
| [FunASR two-pass protocol](https://github.com/modelscope/FunASR/blob/main/runtime/docs/websocket_protocol_zh.md) · [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit) · [Whisper-Streaming](https://github.com/ufal/whisper_streaming) · [SimulStreaming](https://github.com/ufal/SimulStreaming) | Prototype preview behind an opt-in path with a bounded window, stable text, replaceable interim text, and a final result. Measure latency and mixed-language accuracy before deciding whether to extend the public protocol. |
| [sherpa-onnx WebSocket modes](https://k2-fsa.github.io/sherpa/onnx/websocket/index.html) · [Qwen3-ASR streaming](https://github.com/QwenLM/Qwen3-ASR#streaming-inference) | Preserve the aligned file path when testing preview engines. Qwen3-ASR's streaming mode requires vLLM and omits aligned timestamps. |

Run product experiments against the same baseline and target hardware. Results should cover Taiwanese Mandarin, mixed English terms, speech beginning immediately after key-down, speech ending at release, long pauses, and long dictation. Record configuration, model, driver and hardware with each result.

The [V3 feature assessment (Traditional Chinese)](../reports/v3-feature-opportunities.md) ranks six opportunities and gives acceptance scenarios. Two desktop regressions can be reproduced from the repository root with `python -m unittest scripts.tests.test_subtitle_review scripts.tests.test_client_review`.

| Scenario | Expected result |
|---|---|
| Place an existing `meeting.txt` beside `meeting.wav`, disable `file_save_txt`, enable SRT, and transcribe the audio. | The existing note retains its exact bytes and the server result produces a timed SRT. Enabling TXT output uses that path for the transcript. |
| Run the same microphone result with all four combinations of phonetic replacement (`hot`) and custom rules (`hot_rule`). | Only the enabled corrections appear in the output. Recent transcripts retain the original ASR text. |

For missed speech and spurious output during silence, see the [ASR evaluation guide](asr-benchmark.md).
