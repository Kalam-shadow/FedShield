"""Configuration loading and deterministic experiment seeding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random

import yaml


@dataclass(frozen=True)
class FixedNoise:
    max_grad_norm: float
    noise_multiplier: float
    delta: float

    def __post_init__(self) -> None:
        for name in ("max_grad_norm", "noise_multiplier", "delta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.delta >= 1:
            raise ValueError("delta must be less than one")


def parse_privacy(raw: object) -> FixedNoise | None:
    if not isinstance(raw, dict) or type(raw.get("enabled")) is not bool:
        raise ValueError("privacy.enabled must be true or false")
    if not raw["enabled"]:
        if len(raw) != 1:
            raise ValueError("remove privacy parameters when disabled")
        return None
    fields = {"max_grad_norm", "noise_multiplier", "delta"}
    if raw.keys() != fields | {"enabled"}:
        raise ValueError("enabled privacy requires exactly max_grad_norm, noise_multiplier and delta")
    return FixedNoise(**{key: raw[key] for key in fields})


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
    privacy: FixedNoise | None = None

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
        self.require_providers("CIFAR-10", "MobileNetV2")
        self.require_capacity(45_000)

    def require_providers(self, dataset: str, model: str) -> None:
        self.require_ready_for_training()
        if (self.dataset, self.model, self.partition) != (dataset, model, "iid"):
            raise ValueError(f"simulation supports only {dataset}, {model} and iid with these providers")

    def require_capacity(self, training_size: int) -> None:
        if type(training_size) is not int or self.client_count * (self.samples_per_client or 2) > training_size:
            raise ValueError(f"requested client samples exceed the {self.dataset} training split")
        if self.privacy is not None:
            largest = self.samples_per_client or math.ceil(training_size / self.client_count)
            if self.privacy.delta >= 1 / largest:
                raise ValueError("pilot delta must be smaller than 1 / largest client size")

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
    training = {"epochs", "batch_size", "learning_rate", "samples_per_client", "privacy"}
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

    if "privacy" in raw:
        raw["privacy"] = parse_privacy(raw["privacy"])
    return ExperimentConfig(**raw)


def _distinct_values(plan: dict, field: str, minimum: int) -> list:
    values = plan[field]
    if not isinstance(values, list) or len(values) < minimum or len(set(values)) != len(values):
        raise ValueError(f"provide at least {minimum} distinct {field}")
    return values


def _trial_modes(plan: dict, plain_stability: bool) -> dict[str, dict]:
    if plain_stability:
        if "learning_rate" in plan["experiment"]:
            raise ValueError("set learning_rates only")
        rates = _distinct_values(plan, "learning_rates", 2)
        return {f"lr-{rate}": {"learning_rate": rate} for rate in rates}

    modes = {"plain": {}}
    for level in _distinct_values(plan, "noise_multipliers", 1):
        privacy = FixedNoise(plan["max_grad_norm"], level, plan["delta"])
        modes[f"noise-{level}"] = {"privacy": privacy}
    return modes


def load_plan(path: Path, *, plain_stability: bool = False) -> dict[str, ExperimentConfig]:
    """Rotate matched trials within a seed. Keep DP and plain-only plans distinct."""
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings_fields = {"learning_rates"} if plain_stability else {"noise_multipliers", "delta", "max_grad_norm"}
    fields = {"experiment", "seeds"} | settings_fields
    if not isinstance(plan, dict) or plan.keys() != fields:
        raise ValueError("invalid comparison plan fields")
    seeds = _distinct_values(plan, "seeds", 2)
    settings = plan["experiment"]
    if not isinstance(settings, dict) or {"seed", "privacy"}.intersection(settings):
        raise ValueError("experiment must contain only shared training settings")

    modes = _trial_modes(plan, plain_stability)
    trials = {}
    names = list(modes)
    for index, seed in enumerate(seeds):
        # Rotate the order so the same setting does not always run first.
        start = index % len(names)
        for name in names[start:] + names[:start]:
            config = ExperimentConfig(seed=seed, **modes[name], **settings)
            config.require_simulation()
            trials[f"seed-{seed}/{name}"] = config
    return trials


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
