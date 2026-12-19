"""Manage the headless Intel Ventura source profile."""
import argparse
import asyncio
from base64 import b64encode
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4
import wave

from fork_server import native_macos as native
from fork_server.qwen_override import SOURCE_ENV, configured_qwen_override

MODELS = ("musci-q4_k", "musci-q8_0")
LOOPBACK = "127.0.0.1"
PHRASE = "A bright red bicycle waits beside the station."


def host_value(*argv):
    return subprocess.check_output(argv, text=True, timeout=10).strip()


def probe():
    program = native.STATE / "build/vulkan/probe"
    if not program.is_file():
        raise ValueError("Run setup vulkan to build the Radeon probe.")
    return subprocess.run([str(program)], check=True, capture_output=True, text=True, timeout=20).stdout


def model_asset(alias):
    manifest = configured_qwen_override({SOURCE_ENV: alias})
    filename = Path(urlsplit(manifest.url).path).name
    return manifest, native.STATE / "models" / filename


def verify_asset(path, manifest):
    if path.stat().st_size != manifest.size:
        raise ValueError(f"{path.name} has the wrong size.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != manifest.sha256:
        raise ValueError(f"{path.name} failed its pinned SHA-256 check.")


def fetch_model(alias):
    manifest, path = model_asset(alias)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".download-", delete=False) as file:
            pending = Path(file.name)
        try:
            subprocess.run(
                ["/usr/bin/curl", "-q", "-fLsS", "--connect-timeout", "15", "--max-time", "1500",
                 "--retry", "2", "-o", str(pending), manifest.url], check=True, timeout=1550,
            )
            verify_asset(pending, manifest)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    else:
        verify_asset(path, manifest)
    print(f"Verified {path.name} ({manifest.size} bytes, SHA-256 {manifest.sha256}).")


def server_environment(args):
    if args.backend == "cpu" and (args.device is not None or args.trace_vulkan):
        raise ValueError("--device and --trace-vulkan require --backend vulkan.")
    manifest, path = model_asset(args.model)
    if not path.is_file():
        raise ValueError(f"Fetch the checkpoint with scripts/macos-intel.sh model {args.model}.")
    verify_asset(path, manifest)
    runtime = native.STATE / "build" / args.backend / "bin/crispasr"
    if not runtime.is_file() or not os.access(runtime, os.X_OK):
        raise ValueError(f"Build the runtime with scripts/macos-intel.sh setup {args.backend}.")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CAPSWRITER_", "CRISPASR_", "GGML_", "MVK_", "VK_"))}
    env.update({
        native.STATE_ENV: "1",
        native.PORT_ENV: str(args.port),
        SOURCE_ENV: args.model,
        "CAPSWRITER_QWEN_GGUF_BACKEND": args.backend,
        "CAPSWRITER_USER_DIR": str(native.STATE / "user"),
        "CAPSWRITER_LOG_DIR": str(native.STATE / "logs"),
    })
    if args.backend == "vulkan":
        index, name = native.select_device(probe(), args.device)
        env[native.DEVICE_ENV] = f"{index}\t{name}"
        if args.trace_vulkan:
            env[native.TRACE_ENV] = "1"
        print(f"Physical Vulkan device {index} is {name}.", flush=True)
    print(f"Starting {path.name} with {args.backend} on ws://{LOOPBACK}:{args.port}.", flush=True)
    return env


async def known_audio(port, samples, process):
    import numpy as np
    from websockets.asyncio.client import connect

    audio = np.frombuffer(samples, dtype="<i2").astype("<f4") / 32768
    task = str(uuid4())
    message = {
        "task_id": task, "source": "mic", "is_final": True, "time_start": time.time(),
        "language": "auto", "data": b64encode(audio.tobytes()).decode("ascii"),
    }
    deadline = time.monotonic() + 190
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError("Server exited before becoming ready. Inspect the verification log.")
        try:
            connection = await connect(f"ws://{LOOPBACK}:{port}", subprotocols=["binary"],
                                       proxy=None, open_timeout=1, close_timeout=1)
        except (OSError, TimeoutError):
            await asyncio.sleep(0.2)
            continue
        async with asyncio.timeout(120):
            try:
                await connection.send(json.dumps(message))
                while True:
                    reply = json.loads(await connection.recv())
                    if reply["task_id"] == task and reply["is_final"]:
                        return reply
            finally:
                await connection.close()
    raise ValueError("Server did not become ready on loopback within 190 seconds.")


def live_group(pgid):
    listing = host_value("/bin/ps", "-axo", "pgid=,state=")
    return any(int(group) == pgid and not state.startswith("Z")
               for group, state in (row.split() for row in listing.splitlines()))


async def verify_server(port, samples, env, log):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    signals = (signal.SIGINT, signal.SIGTERM)
    for signum in signals:
        loop.add_signal_handler(signum, task.cancel)
    try:
        process = subprocess.Popen([sys.executable, "-B", "-s", "start_server.py"], cwd=native.ROOT,
                                   env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            reply = await known_audio(port, samples, process)
        except asyncio.CancelledError:
            reply = None
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            # The detached group can outlive its leader. Signal it before
            # consulting ps, which can fail or hang during shutdown.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            else:
                process.wait(timeout=3)
                deadline = time.monotonic() + 3
                while live_group(process.pid):
                    if time.monotonic() >= deadline:
                        raise ValueError("The verification process group still contains live processes.")
                    time.sleep(0.05)
        return reply
    finally:
        for signum in signals:
            loop.remove_signal_handler(signum)


def verify(args):
    with socket.socket() as reserve:
        reserve.bind((LOOPBACK, 0))
        args.port = reserve.getsockname()[1]
    args.trace_vulkan = args.backend == "vulkan"
    env = server_environment(args)
    with tempfile.TemporaryDirectory(dir=native.STATE / "tmp") as folder:
        aiff, wav = Path(folder) / "sample.aiff", Path(folder) / "sample.wav"
        subprocess.run(["/usr/bin/say", "-v", "Samantha", "-o", aiff, PHRASE], check=True, timeout=30)
        subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav],
                       check=True, timeout=30)
        with wave.open(str(wav), "rb") as clip:
            assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 16000)
            frames = clip.getnframes()
            samples = clip.readframes(frames)
    with tempfile.NamedTemporaryFile(dir=native.STATE / "logs", prefix="verify-", suffix=".log",
                                     delete=False) as log:
        print(f"Verification log {log.name}", flush=True)
        reply = asyncio.run(verify_server(args.port, samples, env, log))
        text = Path(log.name).read_text(errors="replace")
    ports = {args.port, *map(int, re.findall(r"^CrispASR loopback port (\d+)\.$", text, re.M))}
    for number in ports:
        with socket.socket() as client:
            client.settimeout(0.5)
            if client.connect_ex((LOOPBACK, number)) == 0:
                raise ValueError(f"The verification listener on port {number} is still active.")
    shutdown = f"All {len(ports)} test listeners are closed and the verification process group is stopped."
    if reply is None:
        raise ValueError(f"Verification interrupted. {shutdown}")
    if reply.get("error_code") or abs(reply["duration"] - frames / 16000) > 1 / 16000:
        raise ValueError("The final WebSocket response was incomplete.")
    if reply["text"].strip().rstrip(".").casefold() != PHRASE.rstrip(".").casefold():
        raise ValueError("The final transcript differed from the known sentence.")
    if args.backend == "vulkan":
        splits = [line for line in text.splitlines() if line.startswith("## SPLIT #")]
        if not splits or any(not line.startswith("## SPLIT #0: Vulkan0 ") for line in splits):
            raise ValueError("Expected single-device Radeon graph splits.")
        device = env[native.DEVICE_ENV].split("\t", 1)[1]
        if f"CrispASR initialized Vulkan0 on {device} (MoltenVK)." not in text.splitlines():
            raise ValueError("The trace did not confirm operation on the selected Radeon.")
        if not re.search(r"^ *MUL_MAT\b", text, re.M) or not re.search(r"^ *Total time: +[1-9]", text, re.M):
            raise ValueError("The trace did not contain timed Radeon matrix multiplication.")
        print(f"Verified {len(splits)} single-device Radeon graphs and timed matrix multiplication.")
    print(f"Verified {reply['duration']:.3f} s of audio on {args.backend}. Final transcript {reply['text']!r}.")
    print(shutdown)


def port(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("devices")
    subcommands.add_parser("model").add_argument("model", choices=MODELS)
    for command in ("serve", "verify"):
        subparser = subcommands.add_parser(command)
        subparser.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
        subparser.add_argument("--model", choices=MODELS, default=MODELS[0])
        subparser.add_argument("--device", type=int)
        if command == "serve":
            subparser.add_argument("--port", type=port, default=6016)
            subparser.add_argument("--trace-vulkan", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        native.check_host(host_value("/usr/bin/sw_vers", "-productVersion"),
                          host_value("/usr/bin/uname", "-m"),
                          host_value("/usr/sbin/sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"),
                          int(host_value("/usr/sbin/sysctl", "-n", "hw.memsize")))
        if args.command == "devices":
            output = probe()
            if not output:
                raise ValueError("No eligible Radeon. CPU mode is available.")
            print(output, end="")
        elif args.command == "model":
            fetch_model(args.model)
        elif args.command == "verify":
            verify(args)
        else:
            os.execve(sys.executable, [sys.executable, "-B", "-s", "start_server.py"], server_environment(args))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
