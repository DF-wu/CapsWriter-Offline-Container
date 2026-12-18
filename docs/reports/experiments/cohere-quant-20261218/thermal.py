"""Read-only NVIDIA telemetry for the P4 comparison."""
import subprocess
import time


def sample():
    output = subprocess.check_output([
        "nvidia-smi", "-i", "0",
        "--query-gpu=temperature.gpu,clocks.gr,clocks_event_reasons.sw_thermal_slowdown",
        "--format=csv,noheader,nounits",
    ], text=True)
    temp, clock, throttle = output.strip().split(", ")
    return [int(temp), int(clock), throttle]


def cooldown():
    start = time.monotonic()
    while True:
        reading = sample()
        if reading[0] <= 85 and reading[2] == "Not Active":
            return reading
        if time.monotonic() - start > 150:
            raise RuntimeError(f"GPU is still warm: {reading}")
        time.sleep(2)
