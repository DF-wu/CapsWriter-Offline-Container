"""Replay segmented and unsegmented dictation against an isolated v4 WebSocket server."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import wave

import numpy as np
from websockets.sync.client import connect
from fork_server.model_policy import COHERE_STANDARD
from fork_server.qwen_override import configured_full_gguf
from thermal import cooldown, sample


def replay(name, preview, paced=False):
    with wave.open(f"{name}.wav", "rb") as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768
    points = [32000, 57600, len(samples)] if preview else [len(samples)]
    start = time.perf_counter()
    task = f"{name}-{time.time_ns()}"
    def send(begin, end):
        final = end == len(samples)
        if paced:
            time.sleep(max(0, start + end / 16000 - time.perf_counter()))
        sent = time.perf_counter()
        ws.send(json.dumps(dict(task_id=task, source="mic", is_final=final, time_start=time.time(),
                                data=base64.b64encode(samples[begin:end].tobytes()).decode(),
                                seg_duration=1.6 if preview else 60, seg_overlap=0.4 if preview else 4)))
        return sent

    def receive(sent, final):
        reply = json.loads(ws.recv(timeout=45))
        received = time.perf_counter()
        assert reply["is_final"] == final and reply["task_id"] == task and not reply.get("error_code")
        return dict(text=reply["text"], latency=received - sent, elapsed=received - start)

    spans = list(zip([0, *points[:-1]], points))
    if backend == "cpu" and paced:
        # Do not wait for a slow preview before sending the rest of the audio.
        with ThreadPoolExecutor(max_workers=1) as sender:
            sends = [sender.submit(send, begin, end) for begin, end in spans]
            parts = [receive(f.result(), end == len(samples)) for f, end in zip(sends, points)]
    else:
        parts = [receive(send(begin, end), end == len(samples)) for begin, end in spans]
    return dict(name=name, preview=preview, paced=paced, parts=parts)


backend = sys.argv[1]
assert backend in ("cpu", "cuda")
cases = json.loads(Path("cases.json").read_text())
selected = [c["name"] for group in ("tw", "mix") for c in
            [x for x in cases if x["group"] == group and 3.65 < x["seconds"] < 5.15][:12]]
# Only create fresh symlinks in a dedicated empty mount. No installer or production volume.
if backend == "cpu":
    selected = selected[:2] + selected[12:14]
root = Path("/src/models")
assert root.is_mount() and not list(root.iterdir())
os.environ.update(CAPSWRITER_MODEL_TYPE=COHERE_STANDARD, CAPSWRITER_COHERE_BACKEND=backend,
                  CAPSWRITER_NUM_THREADS="4", CAPSWRITER_SERVER_ADDR="127.0.0.1",
                  CAPSWRITER_HTTP_API_ENABLE="false", CAPSWRITER_ENABLE_TRAY="false")
source = configured_full_gguf(COHERE_STANDARD)
binary_dir = Path("/src") / source.runtime_path.parent
binary_dir.parent.mkdir(exist_ok=True)
binary_dir.symlink_to(Path.cwd() / ("crispasr-linux-x86_64-cuda" if backend == "cuda" else "crispasr-linux-x86_64"))
model = Path("/src") / source.model_path
model.parent.mkdir()
for port, quant in enumerate(sys.argv[2:], 16016):
    os.environ["CAPSWRITER_SERVER_PORT"] = str(port)
    if backend == "cuda":
        print("cooldown", quant, cooldown())
    model.symlink_to(Path.cwd() / f"cohere-transcribe-2-{quant}.gguf")
    prefix = os.environ.get("REPLAY_PREFIX", "ws")
    with open(f"{prefix}-{quant}.log", "wb") as log:
        p = subprocess.Popen([sys.executable, "start_server_docker.py"], cwd="/src", start_new_session=True,
                             stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(200):
            if p.poll() is not None:
                raise RuntimeError("Server exited. Check the scratch log.")
            try:
                ws = connect(f"ws://127.0.0.1:{port}", subprotocols=["binary"])
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("Server startup timed out")
        with ws:
            replay(selected[0], False)
            records = []
            for i, name in enumerate(selected):
                if backend == "cuda" and i % 6 == 0:
                    if sample()[0] >= 87:
                        cooldown()
                    print("temperature", i, sample())
                for mode in (bool(i % 2), not bool(i % 2)):
                    records.append(replay(name, mode, paced=mode and (backend == "cpu" or i in (0, 12))))
            Path(f"{prefix}-{quant}.json").write_text(json.dumps(records, ensure_ascii=False))
            print(quant, len(records), [r["parts"][0] for r in records if r["paced"]])
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        model.unlink()
