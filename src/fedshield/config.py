"""Configuration loading and deterministic experiment seeding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    client_count: int
    rounds: int
    dataset: str | None
    model: str | None
    partition: str | None

    def require_ready_for_training(self) -> None:
        missing = [
            name
            for name in ("dataset", "model", "partition")
            if getattr(self, name) is None
        ]
        if missing:
            raise ValueError(
                "Training configuration is incomplete; choose: "
                + ", ".join(missing)
            )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate the small shared experiment configuration."""
    with Path(path).open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)

    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a YAML mapping")
    if not all(isinstance(key, str) for key in raw):
        raise ValueError("Configuration keys must be strings")

    required = {"seed", "client_count", "rounds"}
    optional = {"dataset", "model", "partition"}
    missing = required - raw.keys()
    extra = raw.keys() - required - optional
    if missing:
        raise ValueError("Missing configuration keys: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(extra)))

    seed = raw["seed"]
    client_count = raw["client_count"]
    rounds = raw["rounds"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if (
        isinstance(client_count, bool)
        or not isinstance(client_count, int)
        or client_count < 2
    ):
        raise ValueError("client_count must be an integer of at least 2")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")

    values: dict[str, str | None] = {}
    for name in optional:
        value = raw.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a non-empty string or null")
        values[name] = value

    return ExperimentConfig(
        seed=seed,
        client_count=client_count,
        rounds=rounds,
        dataset=values["dataset"],
        model=values["model"],
        partition=values["partition"],
    )


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic PyTorch ops."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
