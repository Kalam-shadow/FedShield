"""Run the local CIFAR-10 FedAvg simulation."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

from fedshield.config import ExperimentConfig, load_config
from fedshield.simulation import run_simulation


def git_commit() -> str:
    supplied = os.environ.get("FEDSHIELD_GIT_COMMIT")
    if supplied:
        return supplied
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "git-unavailable-in-container"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML experiment settings. CLI values override YAML.")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/raw"))
    parser.add_argument("--progress", action="store_true", help="Print validation accuracy after each round")
    parser.add_argument("--show-predictions", action="store_true")
    overrides = ("rounds", "client_count", "samples_per_client", "epochs", "batch_size")
    for name in overrides:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config) if args.config else ExperimentConfig(
            seed=42, client_count=2, rounds=3, dataset="CIFAR-10", model="MobileNetV2", partition="iid"
        )
        config = replace(config, **{
            key: value for key, value in vars(args).items() if key in overrides and value is not None
        })
        summary = run_simulation(
            config, git_commit(), args.output_dir,
            progress=args.progress, show_predictions=args.show_predictions,
        )
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
