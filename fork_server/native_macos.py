"""Host and device contract for the native Intel Mac server."""
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".capswriter-macos"
STATE_ENV = "CAPSWRITER_NATIVE_MACOS"
DEVICE_ENV = "CAPSWRITER_NATIVE_MACOS_DEVICE"
TRACE_ENV = "CAPSWRITER_NATIVE_MACOS_TRACE"
PORT_ENV = "CAPSWRITER_NATIVE_MACOS_PORT"


def active():
    return sys.platform == "darwin" and os.environ.get(STATE_ENV) == "1"


def vulkan_options():
    if not active():
        return {}
    index, name = select_device(os.environ.get(DEVICE_ENV, ""))
    return {"vulkan_device": (index, name), "vulkan_trace": os.environ.get(TRACE_ENV) == "1"}


def check_host(version, arch, features, memory):
    ventura = re.fullmatch(r"13\.([0-9]{1,2})(?:\.[0-9]+)?", version)
    if arch != "x86_64" or ventura is None or int(ventura[1]) < 5:
        raise ValueError("This profile requires Intel x86_64 macOS Ventura 13.5 or later in the 13.x series.")
    if not {"AVX2", "FMA", "F16C"} <= {part.rstrip(",") for part in features.upper().split()}:
        raise ValueError("This profile requires AVX2, FMA and F16C.")
    if memory < 16 * 1024**3:
        raise ValueError("This profile requires 16 GiB of RAM.")


def select_device(output, requested=None):
    devices = {}
    for line in output.splitlines():
        index, sep, name = line.partition("\t")
        if not sep or not re.fullmatch(r"[0-9]+", index) or not re.fullmatch(r"AMD Radeon Pro 560X?", name):
            raise ValueError("Unexpected output from the native Radeon probe.")
        index = int(index)
        if index in devices:
            raise ValueError("Duplicate physical Vulkan index.")
        devices[index] = name
    if requested is not None and requested in devices:
        return requested, devices[requested]
    if requested is None and len(devices) == 1:
        return next(iter(devices.items()))
    if requested is None and devices:
        raise ValueError("Multiple eligible Radeon devices. Choose a physical index with --device.")
    raise ValueError("No eligible Radeon for the requested selection. Choose --backend cpu to run on CPU.")
