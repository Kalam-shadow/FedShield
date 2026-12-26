"""Stage only the deployment manifest and entrypoint for the local SuperLink."""

import argparse
from pathlib import Path
from shutil import copy
from subprocess import run
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    training = parser.parse_args().training
    config = Path.home() / ".flwr/config.toml"
    config.parent.mkdir(exist_ok=True)
    with config.open("x", encoding="utf-8") as stream:
        stream.write('[superlink]\ndefault="isolated"\n[superlink.isolated]\n'
                     'address="link:8000"\ninsecure=true\n')
    with TemporaryDirectory() as directory:
        for name in ("pyproject.toml", "grid_app.py"):
            copy(Path(__file__).with_name(name), directory)
        command = ["flwr", "run", ".", "isolated", "--stream"]
        if training:
            command.extend(["--run-config", "training=true"])
        result = run(command, cwd=directory, text=True, capture_output=True, timeout=360)
        log = result.stdout + result.stderr
        print(log)
        result.check_returncode()
        marker = "Grid training finished" if training else "Grid fixture passed"
        if marker not in log or "ServerApp raised an exception" in log:
            raise RuntimeError("managed run did not confirm completion")


if __name__ == "__main__":
    main()
