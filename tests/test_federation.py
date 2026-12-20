import numpy as np
import torch

from fedshield.federation import NumPyFederatedClient, run_two_client_round
from fedshield.model import create_mobilenetv2
from fedshield.training import CifarDataset


def test_two_client_round_produces_aggregated_parameters():
    data = np.random.default_rng(42).integers(
        0,
        255,
        size=(16, 3072),
        dtype=np.uint8,
    )
    labels = np.arange(16, dtype=np.int64) % 10
    dataset = CifarDataset(data, labels)
    global_model = create_mobilenetv2()
    clients = [
        NumPyFederatedClient(
            client_id=f"client-{number}",
            model=create_mobilenetv2(),
            dataset=dataset,
            indices=np.arange(number * 8, (number + 1) * 8),
            device=torch.device("cpu"),
            seed=42 + number,
            epochs=1,
            batch_size=8,
            learning_rate=0.01,
        )
        for number in range(2)
    ]

    aggregated, summary, metrics = run_two_client_round(global_model, clients)
    assert len(aggregated) == len(global_model.state_dict())
    assert summary["fitted_clients"] == 2
    assert len(metrics) == 2
    assert [item["examples"] for item in metrics] == [8.0, 8.0]


def test_one_failed_client_response_does_not_stop_aggregated_round():
    data = np.random.default_rng(7).integers(
        0,
        255,
        size=(8, 3072),
        dtype=np.uint8,
    )
    labels = np.arange(8, dtype=np.int64) % 10
    dataset = CifarDataset(data, labels)
    global_model = create_mobilenetv2()
    client = NumPyFederatedClient(
        client_id="client-0",
        model=create_mobilenetv2(),
        dataset=dataset,
        indices=np.arange(8),
        device=torch.device("cpu"),
        seed=42,
        epochs=1,
        batch_size=8,
        learning_rate=0.01,
    )

    aggregated, summary, metrics = run_two_client_round(
        global_model,
        [client],
    )
    assert len(aggregated) == len(global_model.state_dict())
    assert summary["fitted_clients"] == 1
    assert metrics[0]["examples"] == 8
