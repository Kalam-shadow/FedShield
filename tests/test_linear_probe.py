"""Synthetic plumbing checks for the linear-head arm. No accuracy claim."""

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from fedshield.config import ExperimentConfig, FixedNoise
from fedshield.core.contracts import DataSplits, DatasetProvider
from fedshield.entrypoints.simulation import run_simulation
from fedshield.experiments.comparison import verify_fixed_budgets

spec = importlib.util.spec_from_file_location(
    "linear_probe", Path(__file__).parents[1] / "scripts/experiments/linear_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def synthetic(count):
    return TensorDataset(torch.rand(count, 3, 32, 32), torch.randint(0, 10, (count,)))


def test_head_trains_privately_on_frozen_features(tmp_path):
    images = synthetic(16)
    source = DatasetProvider("SYNTH", lambda test: DataSplits(
        16, lambda i: TensorDataset(*images[torch.as_tensor(i)]), synthetic(8)))
    net = probe.backbone(None, "cpu")
    provider = probe.feature_provider(net, "cpu", source)
    config = ExperimentConfig(
        seed=1, client_count=2, rounds=2, dataset=provider.name, model="LinearHead",
        partition="iid", batch_size=4, learning_rate=0.5, samples_per_client=8)
    result = run_simulation(
        replace(config, privacy=FixedNoise(1.0, 1.0, 1e-5)), "test", tmp_path / "run",
        evaluate_test=False, dataset_provider=provider, model_provider=probe.HEAD)
    assert {report["steps"] for report in result["accounting"].values()} == {4}
    assert not any(p.requires_grad for p in net.parameters())


def test_budget_preflight_rejects_a_cap_below_the_planned_epsilon():
    config = ExperimentConfig(
        seed=45, client_count=2, rounds=10, dataset="CIFAR-10-features",
        model="LinearHead", partition="iid", epochs=1, batch_size=64,
        learning_rate=0.5, samples_per_client=2048,
        privacy=FixedNoise(1.0, 1.485, 1e-5))

    with pytest.raises(ValueError, match="exceeds"):
        verify_fixed_budgets({"eps2": config}, {1.485: 1.0})
