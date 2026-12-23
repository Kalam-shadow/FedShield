import json
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from fedshield import simulation
from fedshield.config import load_config
from scripts import baseline_run


def test_configured_simulation_runs_with_overrides_and_local_partitions(tmp_path, monkeypatch):
    # Tiny CPU model and synthetic inputs exercise the CLI without downloading CIFAR-10.
    labels = np.arange(12) % 10
    pixels = np.repeat(labels[:, None], 3072, axis=1).astype(np.uint8)
    data = (pixels, labels)
    monkeypatch.setattr(simulation, "load_cifar10", lambda root: (data, data, data))
    monkeypatch.setattr(simulation, "create_mobilenetv2",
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
    monkeypatch.setattr(simulation, "create_mobilenetv2", torch.nn.Identity)
    runtime, _ = simulation.build_runtime(config, data, torch.device("cpu"))
    parts = [client.dataset.labels for client in runtime.clients]
    assert [len(part) for part in parts] == [4, 4, 4]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), labels)


def test_preserves_existing_evidence(tmp_path):
    existing = tmp_path / "round-1-metrics.json"
    existing.write_text("previous")
    with pytest.raises(FileExistsError, match="fresh"):
        simulation.run_simulation(load_config("configs/baseline.yaml"), "example", tmp_path)
    assert existing.read_text() == "previous"
