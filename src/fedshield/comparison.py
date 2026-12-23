"""Predeclared, paired validation runs for the fixed-noise comparison."""

from pathlib import Path
from time import perf_counter

import yaml

from .config import ExperimentConfig, FixedNoise
from .simulation import run_simulation
from .training import write_metrics


def load_plan(path: Path) -> dict[str, ExperimentConfig]:
    """Expand every seed into the plain control and each fixed noise level."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    fields = {"experiment", "seeds", "noise_multipliers", "delta", "max_grad_norm"}
    if not isinstance(plan, dict) or plan.keys() != fields:
        raise ValueError("invalid comparison plan fields")
    seeds = plan["seeds"]
    levels = plan["noise_multipliers"]
    if not isinstance(seeds, list) or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least two distinct seeds")
    if not isinstance(levels, list) or not levels or len(set(levels)) != len(levels):
        raise ValueError("provide distinct noise multipliers")
    settings = plan["experiment"]
    if not isinstance(settings, dict) or {"seed", "privacy"}.intersection(settings):
        raise ValueError("experiment must contain only shared training settings")

    modes = {"plain": None}
    for level in levels:
        privacy = FixedNoise(plan["max_grad_norm"], level, plan["delta"])
        modes[f"noise-{level}"] = privacy

    trials = {}
    names = list(modes)
    for index, seed in enumerate(seeds):
        # Rotate the order so the same setting does not always run first.
        start = index % len(names)
        for name in names[start:] + names[:start]:
            config = ExperimentConfig(seed=seed, privacy=modes[name], **settings)
            config.require_simulation()
            trials[f"seed-{seed}/{name}"] = config
    return trials


def run_comparison(plan: Path, output: Path, commit: str) -> None:
    trials = load_plan(plan)
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.yaml").write_bytes(plan.read_bytes())
    for index, (name, config) in enumerate(trials.items(), 1):
        print(f"Trial {index}/{len(trials)} | {name}", flush=True)
        directory = output / name
        started = perf_counter()
        result = run_simulation(config, commit, directory, evaluate_test=False, progress=True)
        result["wall_seconds"] = perf_counter() - started
        write_metrics(directory / "result.json", result)
        print(f"Completed {name} in {result['wall_seconds']:.1f} s", flush=True)
