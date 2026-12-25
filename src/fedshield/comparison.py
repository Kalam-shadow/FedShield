"""Run a paired study, preserving completed trials across interruptions."""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from .config import load_plan
from .results import read_trial
from .simulation import run_simulation
from .training import write_metrics


def _prepare(plan: Path, output: Path, commit: str, resume: bool, device: str) -> None:
    settings = {
        "git_commit": commit,
        "torch": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "device": device,
    }
    snapshot = output / "plan.yaml"
    environment = output / "environment.json"
    if resume:
        if commit == "git-unavailable-in-container":
            raise ValueError("resuming requires the original source revision")
        if snapshot.read_bytes() != plan.read_bytes():
            raise ValueError("comparison plan changed")
        if settings != json.loads(environment.read_text(encoding="utf-8")):
            raise ValueError("comparison environment or revision changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        snapshot.write_bytes(plan.read_bytes())
        write_metrics(environment, settings)


def run_comparison(
    plan: Path, output: Path, commit: str, *, resume: bool = False, require_cuda: bool = False,
    plain_stability: bool = False,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if require_cuda and device != "cuda":
        raise RuntimeError("CUDA required. Check GPU access and the PyTorch build before training.")
    trials = load_plan(plan, plain_stability=plain_stability)
    _prepare(plan, output, commit, resume, device)
    for index, (name, config) in enumerate(trials.items(), 1):
        directory = output / name
        if resume and directory.exists():
            previous = read_trial(directory, config)
            if previous["git_commit"] != commit or previous["device"] != device:
                raise ValueError(f"wrong revision or device for {name}")
            print(f"Verified completed trial {name}", flush=True)
            continue

        # Only complete runs get the planned name. A retry always starts with
        # fresh weights and accountant state, leaving the partial run intact.
        attempt = directory.with_name(f"{directory.name}.partial-{uuid4().hex}")
        print(f"Trial {index}/{len(trials)} | {name}", flush=True)
        started = perf_counter()
        result = run_simulation(config, commit, attempt, evaluate_test=False, progress=True)
        result["wall_seconds"] = perf_counter() - started
        write_metrics(attempt / "result.json", result)
        attempt.rename(directory)
        print(f"Completed {name} in {result['wall_seconds']:.1f} s", flush=True)
