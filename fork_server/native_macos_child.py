"""Tie a native CrispASR process to its owning worker's pipe."""

import select
import signal
import subprocess
import sys


def main(argv: list[str]) -> int:
    # The CapsWriter parent handles interactive signals. The worker's pipe
    # has exactly one writer, so EOF also covers SIGKILL and startup races.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    lease = sys.stdin.fileno()
    if select.select([lease], [], [], 0)[0]:
        return 0
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
    try:
        while (status := child.poll()) is None:
            if select.select([lease], [], [], 0.1)[0]:
                break
        else:
            return status
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
