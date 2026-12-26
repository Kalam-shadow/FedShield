"""Run a paired study, preserving completed trials across interruptions."""

import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from fedshield.config import ExperimentConfig, load_plan
from .results import expected_epsilon, read_trial
from fedshield.entrypoints.simulation import run_simulation
from .metrics import write_metrics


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


G4_CAPS = {2.679: 2, 1.614: 4, 1.060: 8}
COHORT_CAPS = {1.485: 2, 1.011: 4, 0.751: 8}


def verify_fixed_budgets(trials: dict[str, ExperimentConfig], caps: dict[float, float]) -> None:
    """Check each fixed schedule before starting even the plain controls."""
    if not caps or {c.privacy.noise_multiplier for c in trials.values() if c.privacy} != caps.keys():
        raise ValueError("expected a budget for every noise multiplier")
    for config in trials.values():
        privacy = config.privacy
        if privacy is None:
            continue
        if config.samples_per_client is None or privacy.delta > 1e-5:
            raise ValueError("G4 requires fixed client sizes and delta at most 0.00001")
        batches = math.ceil(config.samples_per_client / config.batch_size)
        steps = config.rounds * config.epochs * batches
        epsilon = expected_epsilon(privacy, 1 / batches, steps)
        cap = caps[privacy.noise_multiplier]
        if not math.isfinite(cap) or not math.isfinite(epsilon) or epsilon > cap:
            raise ValueError(f"fixed schedule exceeds or cannot verify the epsilon cap {cap}")


def run_comparison(
    plan: Path, output: Path, commit: str, *, resume: bool = False, require_cuda: bool = False,
    plain_stability: bool = False, caps: dict[float, float] | None = None,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if require_cuda and device != "cuda":
        raise RuntimeError("CUDA required. Check GPU access and the PyTorch build before training.")
    trials = load_plan(plan, plain_stability=plain_stability)
    if caps is not None:
        verify_fixed_budgets(trials, caps)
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
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        result = run_simulation(config, commit, attempt, evaluate_test=False, progress=True)
        if device == "cuda":
            torch.cuda.synchronize()
            result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["wall_seconds"] = perf_counter() - started
        write_metrics(attempt / "result.json", result)
        attempt.rename(directory)
        print(f"Completed {name} in {result['wall_seconds']:.1f} s", flush=True)
