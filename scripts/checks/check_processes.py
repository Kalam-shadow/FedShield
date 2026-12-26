"""Check the two independent client processes and coordinator on loopback."""

import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    scripts = Path(__file__).resolve().parents[1]
    commands = [(scripts / "coordinator.py",), (scripts / "client.py", "client-0"),
                (scripts / "client.py", "client-1")]
    env = dict(os.environ, FLWR_TELEMETRY_ENABLED="0")
    processes = []
    try:
        deadline = time.monotonic() + 100
        for command in commands:
            processes.append(subprocess.Popen([sys.executable, *command], env=env))
        while any(p.poll() is None for p in processes):
            if time.monotonic() >= deadline or any(p.returncode for p in processes):
                raise RuntimeError("Flower process failed or timed out")
            time.sleep(0.1)
        if any(p.returncode for p in processes):
            raise RuntimeError("Flower process failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()


if __name__ == "__main__":
    main()
