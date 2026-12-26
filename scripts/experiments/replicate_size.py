"""Replicate the selected plain size contrast on additional seeds."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch

from fedshield.entrypoints.revision import git_commit
from fedshield.config import ExperimentConfig, load_plan
from fedshield.experiments.results import read_trial
from fedshield.entrypoints.simulation import run_simulation
from fedshield.experiments.metrics import write_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", required=True, action="store_true")
    parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    plan = load_plan(Path("configs/plain-size.yaml"), plain_stability=True)
    reference = plan["seed-42/lr-0.003"]
    output = Path("experiments/raw/replication")
    output.mkdir(exist_ok=False)
    commit = git_commit()
    for seed in (45, 46, 47):
        for size in ((512, 2048) if seed % 2 else (2048, 512)):
            config: ExperimentConfig = replace(reference, seed=seed, samples_per_client=size)
            directory = output / f"seed-{seed}" / str(size)
            started = perf_counter()
            result = run_simulation(config, commit, directory, evaluate_test=False)
            result["wall_seconds"] = perf_counter() - started
            write_metrics(directory / "result.json", result)
            read_trial(directory, config)
            print(seed, size, result["validation"], flush=True)


if __name__ == "__main__":
    main()
