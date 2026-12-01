# Evaluate ASR candidates on your own audio

Run the same clips through two CapsWriter servers to compare transcription error and complete HTTP request time. Use a fixed corpus of consented audio and checked reference transcripts. Include Taiwan Mandarin, English and mixed dictation. Cover background noise, named entities and long pauses. Public starting points include [Common Voice Taiwan Mandarin](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) and [ASCEND Mandarin–English conversations](https://github.com/HLTCHKUST/ASCEND).

## Run the comparison

Start each server with its desired engine, device and decoding settings. Both endpoints need to accept the `verbose_json` response format. Run the evaluator from the repository root on Python 3.10–3.12 with the standard library. [Transcription API](openai-api.md)

Create a UTF-8 JSON Lines file with one object per clip. Audio paths may be absolute or relative to the manifest directory. An optional `language` hint is sent to every endpoint. Leave it absent when testing language detection. An optional `duration_seconds` supplies one common denominator when the local file cannot be read by Python's WAV reader.

```jsonl
{"id":"taiwan-01","audio":"audio/taiwan-01.wav","reference":"今天要整理會議紀錄","metric":"cer","language":"zh"}
{"id":"english-01","audio":"audio/english-01.wav","reference":"Open the editor","metric":"wer","language":"en"}
{"id":"mixed-01","audio":"audio/mixed-01.flac","reference":"用 CapsWriter 開啟 terminal","metric":"mer","duration_seconds":2.4}
{"id":"room-tone","audio":"audio/room-tone.wav","case_type":"silence"}
```

Speech clips use the default `case_type` of `speech` and need a reference plus a metric. For a clip with no spoken words, such as room tone or keyboard noise, set `case_type` to `silence`, omit `metric`, and omit `reference` or supply an empty string. The annotation is local to the evaluator and leaves the transcription request unchanged.

Use environment variables for endpoint API keys. The command works in PowerShell and POSIX shells.

```text
python -m scripts.benchmark_asr corpus.jsonl --endpoint baseline=http://127.0.0.1:6017 --endpoint candidate=http://127.0.0.1:7017 --key-env baseline=CAPS_BASELINE_KEY --key-env candidate=CAPS_CANDIDATE_KEY --warmup 2 --repeat 3
```

The request defaults to the wire model ID `whisper-1`. Use `--model candidate=MODEL_ID` when the endpoint exposes a different compatible ID. Select the CapsWriter inference engine on its server.

## Read the report

- **CER, WER and MER.** Case-insensitive Unicode normalization ignores punctuation. CER scores characters. WER scores words. Mandarin–English MER scores each Han character and each non-Han word. Error rates divide total edit distance by total reference tokens across trials that succeeded on all endpoints. Use the script and spoken-number style you want to measure in the references.
- **Latency and real-time factor.** Each endpoint reports p50 and p95 over its successful measured requests using nearest-rank percentiles. Time includes reading and uploading the file, server processing, network transfer and JSON decoding. Real-time factor divides request time by the manifest or local WAV duration. A factor of 1.0 is real time. Trials with unknown duration are omitted from this distribution.
- **Whole-clip omissions and false activations.** In report schema 2, `blank_speech` counts speech clips whose response text is empty or whitespace. `silence_false_activations` counts silence clips with any visible output, including punctuation. Each rate divides the event count by that category's `matched_trials`, the number of measured trials that succeeded on every endpoint. With zero matching observations the rate is `null`. A blank speech transcript still incurs deletions in CER, WER or MER. Silence has no reference tokens and is excluded from those three scores.
- **Individual outcomes.** The `classification` of a successful trial is `speech_text`, `blank_speech`, `correct_silence`, or `false_activation`. A failed request has a null classification and a failure code. For example, send two speech clips and two silence clips to every endpoint. If all succeed and an endpoint drops one utterance and emits text for one quiet clip, both of its rates are 1/2. A nonempty transcript with wrong words contributes edit errors and counts as `speech_text`.
- **Coverage.** Runs are serial and rotate the first endpoint for each clip and round. Warmup cycles through clips in manifest order and stays outside the distributions. Any failure returns exit code 1 and still emits a JSON report with case IDs, scores and safe failure codes. Use nonsensitive case IDs and endpoint names when sharing results.

Keep hardware, model revision, decoding parameters, manifest, hints and runtime state with the report. Use separate runs for cold and warm behavior. Measure release-to-insertion latency and preview stability separately. [V3 readiness criteria](v3-readiness.md)

## axolotl results

On 2026-12-01 two CPU containers on the same Linux x86-64 host transcribed eight public recordings totalling 25.43 seconds. Each container had a 6-vCPU quota and `CAPSWRITER_NUM_THREADS=4` on a shared Xeon E5-2680 v4 host. Both ran commit `496099c` with default decoding and automatic language detection. Each endpoint received the first clip once for warmup and each clip once for scoring, alternating the first endpoint. [Per-request measurements](../reports/axolotl-musci-q4k-20261201.json)

| Model and runtime | Taiwan Mandarin CER | Mandarin–English MER | HTTP median | HTTP P95 | Successes |
|---|---:|---:|---:|---:|---:|
| Official Qwen3-ASR-1.7B, split ONNX + Q5_K | 1/30 (3.33%) | 10/34 (29.41%) | 5.66 s | 7.45 s | 8/8 |
| Musci, full Q4_K with CrispASR | 1/30 (3.33%) | 11/34 (32.35%) | 3.42 s | 5.23 s | 8/8 |

On these clips Musci responded faster and made one more mixed-language edit. The weights, quantization and runtime all differ. With eight observations the P95 is the slowest request. Measuring everyday dictation also requires more speakers, longer utterances and desktop timing.

To repeat the run, use the pinned dataset revisions and zero-based row indices below, in order. Keep the original audio bytes and reference text, use `ffprobe` for `duration_seconds`, omit `language` and pass `--warmup 1 --repeat 1` to the benchmark above.

| Source and licence | Config / split / rows | Reference and metric |
|---|---|---|
| [Common Voice 25 zh-TW, CC0](https://huggingface.co/datasets/OpenFormosa/common_voice_25_zh-TW/tree/9e969df60ad63f812b68a755581c961bc967673d) | `default/test`, 0, 1, 2, 3 | `sentence`, CER |
| [ASCEND, CC BY-SA 4.0](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424) | `main/test`, 4, 9, 28, 55 | `transcription`, MER. First four rows containing both Han characters and two consecutive English letters. |
