"""Measure the v4 loopback adapter. Run only with verified weights in a scratch volume."""
import json
import sys
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from core.server.engines.qwen_full_gguf import CrispASREngine
from core.server.schema import NativeTranscription
from core.server.worker.pipeline import decode_segment
from thermal import cooldown, sample


def waveform(name):
    with wave.open(f"{name}.wav", "rb") as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768


def gpu_processes():
    if backend != "cuda":
        return {}
    rows = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits",
    ], text=True)
    return dict(tuple(int(s) for s in row.split(",")) for row in rows.splitlines() if row.strip())


def memory():
    status = Path(f"/proc/{engine._process.pid}/status").read_text().splitlines()
    hwm = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
    new = [mb for pid, mb in gpu_processes().items() if pid not in before]
    return dict(hwm_kib=hwm, gpu_mib=new[0] if len(new) == 1 else None)


def recognize(case, mode="mic", language="auto"):
    samples = audio[case]
    start = time.perf_counter()
    if mode == "native":
        result = engine.transcribe_native(NativeTranscription(f"{case}.wav", "verbose_json", None),
                                          context="", language="auto", cancelled=lambda: False)
        text = result["text"]
    else:
        result = decode_segment(engine, None, samples, sample_rate=16000, source=mode,
                                context="", language=language)
        text = result.text
    elapsed = time.perf_counter() - start
    return dict(name=case, mode=mode, seconds=elapsed, text=text)


backend = sys.argv[1]
repeat = sys.argv[2] == "--repeat"
cases = json.loads(Path("cases.json").read_text())
audio = {case["name"]: waveform(case["name"]) for case in cases}
runtime = Path("crispasr-linux-x86_64" + ("-cuda" if backend == "cuda" else "")) / "crispasr"
timed = ["tw-0000", "mix-0009", "en-0000"]
for quant in sys.argv[3 if repeat else 2:]:
    check = repeat and backend == "cuda"
    telemetry = [cooldown()] if check else []
    path = Path(f"cohere-transcribe-2-{quant}.gguf")
    before = gpu_processes()
    start = time.perf_counter()
    engine = CrispASREngine(path, runtime, backend=backend, cohere=True, threads=4)
    data = dict(backend=backend, quant=quant, size=path.stat().st_size, load=time.perf_counter() - start)
    try:
        data["cold"] = recognize(timed[0])
        data["loaded"] = memory()
        print(backend, quant, data, flush=True)
        data["timed"] = [recognize(k) for _ in range(5 if backend == "cuda" else 3) for k in timed]
        data["short"] = memory()
        if check:
            telemetry.append(sample())
        print("timed", [round(d["seconds"], 3) for d in data["timed"]], data["short"])
        data["long"] = []
        for _ in range(3 if backend == "cuda" else 1):
            if check and telemetry[-1][0] >= 87:
                cooldown()
            data["long"].append(recognize("long-0000", "native"))
            if check:
                telemetry.append(sample())
        data["telemetry"] = telemetry
        data["file"] = memory()
        print("long", [round(d["seconds"], 3) for d in data["long"]], data["file"])
        if repeat and backend == "cuda":
            data["forced"] = [recognize(c["name"], language="zh") for c in cases
                              if c["group"] == "mix" or (c["group"] == "tw" and c["index"] < 24)]
        elif backend == "cuda":
            data["trials"] = []
            for i, case in enumerate(cases):
                if case["group"] == "long":
                    continue
                data["trials"].append(recognize(case["name"]))
                if i % 50 == 49:
                    print("trials", quant, i + 1)
            data["end"] = memory()
        prefix = ("repeat-" if repeat else "") + backend
        Path(f"{prefix}-{quant}.json").write_text(json.dumps(data, ensure_ascii=False))
    finally:
        engine.cleanup()
