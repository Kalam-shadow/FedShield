"""Configuration loading and deterministic experiment seeding."""

from __future__ import annotations

from dataclasses import dataclass
import math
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
    epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.01
    samples_per_client: int | None = None

    def __post_init__(self) -> None:
        for name, minimum in (("seed", 0), ("client_count", 2), ("rounds", 1),
                              ("epochs", 1), ("batch_size", 1), ("samples_per_client", 2)):
            value = getattr(self, name)
            if name == "samples_per_client" and value is None:
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if (type(self.learning_rate) not in (int, float)
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError("learning_rate must be finite and positive")

    def require_simulation(self) -> None:
        self.require_ready_for_training()
        if (self.dataset, self.model, self.partition) != ("CIFAR-10", "MobileNetV2", "iid"):
            raise ValueError("simulation supports only CIFAR-10, MobileNetV2 and iid")
        if self.client_count * (self.samples_per_client or 2) > 45_000:
            raise ValueError("requested client samples exceed the CIFAR-10 training split")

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
    training = {"epochs", "batch_size", "learning_rate", "samples_per_client"}
    missing = required - raw.keys()
    extra = raw.keys() - required - optional - training
    if missing:
        raise ValueError("Missing configuration keys: " + ", ".join(sorted(missing)))
    if extra:
        raise ValueError("Unknown configuration keys: " + ", ".join(sorted(extra)))

    for name in optional:
        value = raw.get(name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a non-empty string or null")
        raw.setdefault(name, None)

    return ExperimentConfig(**raw)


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
