"""Prospective plain-only diagnostic. See docs/learning-controls.md."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from fedshield.core import RoundRequest, run_round
from fedshield.data import partition_indices
from fedshield.federation import NumPyFederatedClient, SimulationRuntime
from fedshield.flower import FlowerFedAvg
from fedshield.model import model_parameters, set_model_parameters
from fedshield.providers import CIFAR10, MOBILENET
from fedshield.training import evaluate, make_optimizer, train_local, write_metrics

ARMS = ("fed-repeat", "fed-fresh", "solo", "pooled", "central", "central-fresh")
RATE = 0.003


def chunks(parts, arm, block):
    start = (block - 1) * 512 if arm.endswith("-fresh") else 0
    groups = [p[start:start + 512] for p in parts]
    if len(groups) != 2 or any(len(g) != 512 for g in groups):
        raise ValueError("expected two complete chunks")
    if arm == "solo":
        return groups[:1]
    return groups if arm.startswith("fed-") else [np.concatenate(groups)]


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
