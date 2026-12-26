"""Fixed-noise record-level DP-SGD in the local research simulator."""

from dataclasses import dataclass
import math
import time

import opacus
import torch
from opacus import PrivacyEngine
from torch.utils.data import DataLoader, Subset

from fedshield.config import FixedNoise
from fedshield.extensions.training.pytorch import make_optimizer


def _fresh_generator(device="cpu") -> torch.Generator:
    # The experiment seed is public. Never derive noise or sample draws from it.
    generator = torch.Generator(device=device)
    generator.seed()
    return generator


def _private_step(model, optimizer, inputs, targets):
    optimizer.zero_grad(set_to_none=True)
    if len(targets):
        loss = torch.nn.functional.cross_entropy(model(inputs), targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite local training loss")
        loss.backward()
    else:
        # A Poisson draw can be empty. Keep the noise and accountant step,
        # without asking the model to handle an empty training batch.
        for param in optimizer.params:
            param.grad_sample = param.new_empty((0, *param.shape))
    optimizer.step()


@dataclass(frozen=True)
class FixedSchedule:
    """Bind the actual Opacus draws to the horizon used in fixed-plan preflight."""

    sample_rate: float
    round_steps: int
    rounds: int

    def check(self, sample_rate, completed, scheduled):
        if sample_rate != self.sample_rate or scheduled != self.round_steps:
            raise RuntimeError("sampling or step count differs from the fixed schedule")
        if completed % self.round_steps or completed + scheduled > self.round_steps * self.rounds:
            raise RuntimeError("partial or exhausted fixed schedule")


class FixedNoiseTrainer:
    """One instance per client. Retain the accountant across FedAvg rounds."""

    def __init__(self, config: FixedNoise, schedule: FixedSchedule | None = None):
        self.config = config
        self.schedule = schedule
        self.engine = PrivacyEngine(accountant="rdp", secure_mode=False)
        self.subset = None
        self.steps = 0

    def __call__(self, *, model, dataset, indices, epochs, batch_size, learning_rate, seed, device):
        started = time.perf_counter()
        if self.subset is None:
            self.subset = Subset(dataset, indices.tolist())
        elif self.subset.dataset is not dataset or self.subset.indices != indices.tolist():
            raise ValueError("a client must keep its training partition across rounds")

        torch.manual_seed(seed)
        model.to(device)
        model.train()
        loader = DataLoader(self.subset, batch_size=batch_size, generator=_fresh_generator(), num_workers=0)
        private_model, optimizer, private_loader = self.engine.make_private(
            module=model,
            optimizer=make_optimizer(model, learning_rate),
            data_loader=loader,
            noise_multiplier=self.config.noise_multiplier,
            max_grad_norm=self.config.max_grad_norm,
            clipping="flat",
            poisson_sampling=True,
            noise_generator=_fresh_generator(device),
        )
        before = self.steps
        try:
            self._check_history(private_loader.sample_rate)
            scheduled = epochs * len(private_loader)
            if self.schedule:
                self.schedule.check(private_loader.sample_rate, before, scheduled)
            for _ in range(epochs):
                for inputs, targets in private_loader:
                    if self.steps - before >= scheduled:
                        raise RuntimeError("unexpected extra draw")
                    _private_step(private_model, optimizer, inputs.to(device), targets.to(device))
                    self.steps += 1
            if self.steps - before != scheduled:
                raise RuntimeError("incomplete private round")
        finally:
            optimizer.zero_grad(set_to_none=True)
            private_model.to_standard_module()

        # Training loss depends on raw records and is outside the accountant.
        return {
            "privacy": self.report(private_loader.sample_rate, self.steps - before),
            "duration_seconds": time.perf_counter() - started,
        }

    def _check_history(self, sample_rate: float) -> None:
        expected = [(self.config.noise_multiplier, sample_rate, self.steps)] if self.steps else []
        if self.engine.accountant.history != expected:
            raise RuntimeError("accountant history disagrees with fixed-noise training")

    def report(self, sample_rate: float, round_steps: int) -> dict[str, object]:
        self._check_history(sample_rate)
        epsilon = self.engine.get_epsilon(delta=self.config.delta)
        if not math.isfinite(epsilon):
            raise FloatingPointError("non-finite accountant output")
        return {
            "unit": "one training record within this client",
            "adjacency": "add/remove",
            "accountant": "rdp",
            "opacus_version": opacus.__version__,
            "secure_mode": self.engine.secure_mode,
            "sampling": "poisson",
            "sample_rate": sample_rate,
            "clipping": "flat_l2",
            "max_grad_norm": self.config.max_grad_norm,
            "noise_multiplier": self.config.noise_multiplier,
            "round_steps": round_steps,
            "steps": self.steps,
            "delta": self.config.delta,
            "epsilon": epsilon,
        }
