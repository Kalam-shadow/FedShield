import json
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fedshield.entrypoints import simulation
from fedshield.config import load_config
from fedshield.providers import CIFAR10, DataSplits, DatasetProvider, ModelProvider
from scripts import baseline_run


def test_configured_simulation_runs_with_overrides_and_local_partitions(tmp_path, monkeypatch):
    # Tiny CPU model and synthetic inputs exercise the CLI without downloading CIFAR-10.
    labels = np.arange(12) % 10
    pixels = np.repeat(labels[:, None], 3072, axis=1).astype(np.uint8)
    data = (pixels, labels)
    monkeypatch.setattr("fedshield.extensions.datasets.cifar10.load_cifar10", lambda root: (data, data, data))
    monkeypatch.setattr("fedshield.extensions.models.mobilenet.create_mobilenetv2",
                        lambda: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)))
    monkeypatch.setattr(sys, "argv", [
        "baseline_run.py", "--config", "configs/simulation.yaml", "--output-dir", str(tmp_path),
        "--samples-per-client", "4", "--show-predictions",
    ])
    monkeypatch.setenv("FEDSHIELD_GIT_COMMIT", "example")
    with patch.object(simulation, "build_runtime", wraps=simulation.build_runtime) as build:
        baseline_run.main()
        build.assert_called_once()

    manifest = json.loads((tmp_path / "partition_manifest.json").read_text())
    assert manifest["sample_counts"] == [4, 4, 4]
    initial = json.loads((tmp_path / "round-1-metrics.json").read_text())
    assert "examples" not in initial
    final = json.loads((tmp_path / "round-2-metrics.json").read_text())
    assert final["samples_per_client"] == 4
    assert final["client_count"] == 3
    assert final["git_commit"] == "example"
    assert [m["client_id"] for m in final["client_metrics"]] == ["client-0", "client-1", "client-2"]
    for item in final["examples"]:
        assert set(item["predictions"]) == {"client-0", "client-1", "client-2", "combined"}


def test_training_data_is_partitioned_before_clients_are_created(monkeypatch):
    config = replace(load_config("configs/simulation.yaml"), samples_per_client=4)
    labels = np.arange(12)
    data = (np.zeros((12, 3072), dtype=np.uint8), labels)
    monkeypatch.setattr("fedshield.extensions.datasets.cifar10.load_cifar10", lambda root: (data, data, None))
    runtime, _ = simulation.build_runtime(config, CIFAR10.load(False), torch.device("cpu"),
                                          ModelProvider("identity", torch.nn.Identity))
    parts = [client.dataset.labels for client in runtime.clients]
    assert [len(part) for part in parts] == [4, 4, 4]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), labels)


def test_preserves_existing_evidence(tmp_path):
    existing = tmp_path / "round-1-metrics.json"
    existing.write_text("previous")
    with pytest.raises(FileExistsError, match="fresh"):
        simulation.run_simulation(load_config("configs/baseline.yaml"), "example", tmp_path)
    assert existing.read_text() == "previous"


def test_replace_both_providers_without_cifar_or_gallery(tmp_path):
    config = replace(load_config("configs/simulation.yaml"), dataset="points", model="linear",
                     samples_per_client=4, batch_size=2)
    inputs = torch.arange(24).reshape(12, 2).float() / 24
    labels = torch.arange(12) % 2
    parts, models = [], []

    def subset(indices):
        parts.append(indices)
        return torch.utils.data.TensorDataset(inputs[indices], labels[indices])

    def load(include_test):
        assert not include_test
        validation = torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2))
        return DataSplits(12, subset, validation)

    def create():
        models.append(torch.nn.Linear(2, 2))
        return models[-1]

    summary = simulation.run_simulation(
        config, "test", tmp_path, evaluate_test=False,
        dataset_provider=DatasetProvider("points", load), model_provider=ModelProvider("linear", create),
    )
    assert summary["dataset"] == "points"
    assert summary["model"] == "linear"
    assert summary["validation"]["examples"] == 2
    assert "test" not in summary
    assert len(set(models)) == 4
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(12))
    assert (tmp_path / "model-fedavg-final.pt").is_file()


@pytest.mark.parametrize("size,expected", [(9, "exceed"), (12, "sample count")])
def test_custom_dataset_cannot_silently_shorten_partitions(tmp_path, size, expected):
    config = replace(load_config("configs/simulation.yaml"), dataset="tiny", samples_per_client=4)
    empty = torch.utils.data.TensorDataset(torch.empty(0))
    data = DataSplits(size, lambda indices: empty, empty)
    with pytest.raises(ValueError, match=expected):
        simulation.run_simulation(config, "test", tmp_path, evaluate_test=False,
                                  dataset_provider=DatasetProvider("tiny", lambda include_test: data))
    assert not list(tmp_path.iterdir())


def test_rejects_mislabeled_and_shared_models(tmp_path):
    config = replace(load_config("configs/simulation.yaml"), dataset="points", model="linear",
                     samples_per_client=4)
    sample = torch.utils.data.TensorDataset(torch.ones(4, 2), torch.zeros(4, dtype=torch.long))
    provider = DatasetProvider("points", lambda include_test: DataSplits(12, lambda ids: sample, sample))
    with pytest.raises(ValueError, match="supports only"):
        simulation.run_simulation(config, "test", tmp_path, dataset_provider=provider)
    shared = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="fresh model"):
        simulation.run_simulation(config, "test", tmp_path, evaluate_test=False,
                                  dataset_provider=provider, model_provider=ModelProvider("linear", lambda: shared))
