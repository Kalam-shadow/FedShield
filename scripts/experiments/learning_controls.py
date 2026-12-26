"""Prospective plain-only diagnostic. See docs/learning-controls.md."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from fedshield.core import RoundRequest, run_round
from fedshield.experiments.controls import ARMS, RATE, chunks
from fedshield.experiments.metrics import write_metrics
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.datasets.cifar10 import CIFAR10
from fedshield.extensions.datasets.partition import partition_indices
from fedshield.extensions.models.mobilenet import MOBILENET
from fedshield.extensions.models.pytorch import model_parameters, set_model_parameters
from fedshield.extensions.runtimes.simulation import SimulationRuntime
from fedshield.extensions.training.client import NumPyFederatedClient
from fedshield.extensions.training.pytorch import evaluate, make_optimizer, train_local


def run_arm(data, parts, seed, arm, device):
    torch.manual_seed(seed)
    model = MOBILENET.create().to(device)
    optimizer = make_optimizer(model, RATE) if arm.startswith("central") else None
    clients = []
    if arm.startswith("fed-"):
        for i, group in enumerate(chunks(parts, arm, 1)):
            clients.append(NumPyFederatedClient(
                f"client-{i}", MOBILENET.create().to(device), data.make_subset(group),
                np.arange(512), device, seed + i, 1, 64, RATE,
            ))
    history = []
    for block in range(1, 11):
        groups = chunks(parts, arm, block)
        if clients:
            for client, group in zip(clients, groups, strict=True):
                client.dataset = data.make_subset(group)
            result = run_round(RoundRequest(block, model_parameters(model)),
                               SimulationRuntime(clients), FlowerFedAvg())
            set_model_parameters(model, result.parameters)
        else:
            indices, = groups
            train_local(model, data.make_subset(indices), np.arange(len(indices)),
                        1, 64, RATE, seed, device, optimizer=optimizer)
        history.append(evaluate(model, data.validation, 128, device))
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", required=True, action="store_true")
    parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.use_deterministic_algorithms(True)
    environment = {"commit": os.environ["FEDSHIELD_GIT_COMMIT"],
                   "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    output = Path("experiments/raw/controls")
    output.mkdir(exist_ok=False)
    write_metrics(output / "environment.json", environment)
    data = CIFAR10.load(False)
    for seed in (42, 43, 44):
        parts = partition_indices(np.arange(data.training_size), 2, seed)
        for arm in ARMS:
            history = run_arm(data, parts, seed, arm, torch.device("cuda"))
            write_metrics(output / f"{seed}-{arm}.json", {"seed": seed, "arm": arm,
                                                        "validation": history})
            print(seed, arm, history[-1], flush=True)


if __name__ == "__main__":
    main()
