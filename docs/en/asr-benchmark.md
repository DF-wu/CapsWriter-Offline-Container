# Evaluate ASR candidates on your own audio

Run the same clips through two CapsWriter servers to compare transcription error and complete HTTP request time. Use a fixed corpus of consented audio and checked reference transcripts. Include Taiwan Mandarin, English and mixed dictation. Cover background noise, named entities and long pauses. Public starting points include [Common Voice Taiwan Mandarin](https://mozilladatacollective.com/datasets/cmu5wkw5i00c6o107jnm3t51u) and [ASCEND Mandarin–English conversations](https://github.com/HLTCHKUST/ASCEND).

## Run the comparison

Start each server with its desired engine, device and decoding settings. Both endpoints need to accept the `verbose_json` response format. Run the evaluator from the repository root on Python 3.10–3.12 with the standard library. [Transcription API](openai-api.md)

Create a UTF-8 JSON Lines file with one object per clip. Audio paths may be absolute or relative to the manifest directory. An optional `language` hint is sent to every endpoint. Leave it absent when testing language detection. An optional `duration_seconds` supplies one common denominator when the local file cannot be read by Python's WAV reader.

```jsonl
{"id":"taiwan-01","audio":"audio/taiwan-01.wav","reference":"今天要整理會議紀錄","metric":"cer","language":"zh"}
{"id":"english-01","audio":"audio/english-01.wav","reference":"Open the editor","metric":"wer","language":"en"}
{"id":"mixed-01","audio":"audio/mixed-01.flac","reference":"用 CapsWriter 開啟 terminal","metric":"mer","duration_seconds":2.4}
```

Use environment variables for endpoint API keys. The command works in PowerShell and POSIX shells.

```text
python -m scripts.benchmark_asr corpus.jsonl --endpoint baseline=http://127.0.0.1:6017 --endpoint candidate=http://127.0.0.1:7017 --key-env baseline=CAPS_BASELINE_KEY --key-env candidate=CAPS_CANDIDATE_KEY --warmup 2 --repeat 3
```

The request defaults to the wire model ID `whisper-1`. Use `--model candidate=MODEL_ID` when the endpoint exposes a different compatible ID. Select the CapsWriter inference engine on its server.

## Read the report

- **CER, WER and MER.** Case-insensitive Unicode normalization ignores punctuation. CER scores characters. WER scores words. Mandarin–English MER scores each Han character and each non-Han word. Error rates divide total edit distance by total reference tokens across trials that succeeded on all endpoints. Use the script and spoken-number style you want to measure in the references.
- **Latency and real-time factor.** Each endpoint reports p50 and p95 over its successful measured requests using nearest-rank percentiles. Time includes reading and uploading the file, server processing, network transfer and JSON decoding. Real-time factor divides request time by the manifest or local WAV duration. A factor of 1.0 is real time. Trials with unknown duration are omitted from this distribution.
- **Coverage.** Runs are serial and rotate the first endpoint for each clip and round. Warmup cycles through clips in manifest order and stays outside the distributions. Any failure returns exit code 1 and still emits a JSON report with case IDs, scores and safe failure codes. Use nonsensitive case IDs and endpoint names when sharing results.

Keep hardware, model revision, decoding parameters, manifest, hints and runtime state with the report. Use separate runs for cold and warm behavior. Measure release-to-insertion latency and preview stability separately. [V3 readiness criteria](v3-readiness.md)
