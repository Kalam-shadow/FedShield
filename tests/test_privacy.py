import json
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from torch.utils.data import DataLoader, TensorDataset

from fedshield import simulation
from fedshield.config import FixedNoise, load_config
from fedshield.model import create_mobilenetv2, load_checkpoint
from fedshield.privacy import _private_step


@pytest.mark.parametrize("privacy", [
    None, {}, {"enabled": "yes"}, {"enabled": False, "delta": 1e-5},
    {"enabled": True, "max_grad_norm": 1, "delta": 1e-5},
    {"enabled": True, "max_grad_norm": 1, "noise_multiplier": 1, "delta": 1e-5, "typo": 0},
])
def test_rejects_ambiguous_privacy_settings(tmp_path, privacy):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(dict(seed=0, rounds=1, client_count=2, privacy=privacy)))
    with pytest.raises(ValueError, match="privacy"):
        load_config(path)


@pytest.mark.parametrize("field,value", [
    ("max_grad_norm", 0), ("max_grad_norm", float("inf")),
    ("noise_multiplier", -1), ("noise_multiplier", False), ("noise_multiplier", float("nan")),
    ("delta", 0), ("delta", 1),
])
def test_rejects_invalid_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        replace(FixedNoise(1, 1, 1e-5), **{field: value})


def test_privacy_off_and_pilot_delta(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("seed: 42\nclient_count: 2\nrounds: 1\nprivacy: {enabled: false}")
    assert load_config(path).privacy is None
    config = replace(load_config("configs/dp-pilot.yaml"), privacy=FixedNoise(1, 1, 1 / 128))
    with pytest.raises(ValueError, match="delta"):
        config.require_simulation()


def test_empty_draw_still_gets_noise_and_accounting():
    engine = PrivacyEngine(accountant="rdp")
    model = torch.nn.Linear(2, 2)
    before = model.weight.detach().clone()
    loader = DataLoader(TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.long)), num_workers=0)
    model, optimizer, _ = engine.make_private(
        module=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        data_loader=loader, noise_multiplier=1.0, max_grad_norm=1.0,
    )
    _private_step(model, optimizer, torch.empty(0, 2), torch.empty(0, dtype=torch.long))
    assert engine.accountant.history == [(1.0, 0.25, 1)]
    assert not torch.equal(before, model.to_standard_module().weight)


def test_two_round_mobile_accounting_and_plain_checkpoint(tmp_path, monkeypatch):
    # Non-divisible batches exercise the actual Opacus rate 1/ceil(9/5).
    config = replace(load_config("configs/dp-pilot.yaml"), samples_per_client=9, batch_size=5)
    data = np.random.default_rng(5).integers(0, 256, size=(18, 3072), dtype=np.uint8)
    dataset = (data, np.arange(18) % 10)
    monkeypatch.setattr("fedshield.providers.load_cifar10", lambda root: (dataset, dataset, dataset))
    summary = simulation.run_simulation(config, "example", tmp_path)
    reference = RDPAccountant()
    for number in (1, 2):
        for _ in range(2):
            reference.step(noise_multiplier=1.0, sample_rate=0.5)
        result = json.loads((tmp_path / f"round-{number}-metrics.json").read_text())
        assert len(result["client_metrics"]) == 2
        for item in result["client_metrics"]:
            assert "loss" not in item
            assert item["examples"] == 9
            report = item["privacy"]
            assert report["round_steps"] == 2
            assert report["steps"] == 2 * number
            assert report["sampling"] == "poisson"
            assert report["sample_rate"] == 0.5
            assert report["clipping"] == "flat_l2"
            assert report["max_grad_norm"] == report["noise_multiplier"] == 1.0
            assert report["delta"] == 1e-5
            assert report["epsilon"] == pytest.approx(reference.get_epsilon(delta=1e-5))
            if number == 2:
                assert summary["accounting"][item["client_id"]] == report

    restored = create_mobilenetv2()
    checkpoint = load_checkpoint(tmp_path / "mobilenetv2-fedavg-final.pt", restored)
    assert checkpoint["run_id"] == summary["run_id"]
    assert all(torch.isfinite(param).all() for param in restored.parameters())
    assert np.isfinite(summary["validation"]["loss"])
