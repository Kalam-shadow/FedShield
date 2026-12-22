"""Run a reproducible two-client CIFAR-10 FedAvg baseline."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import argparse
import os

import numpy as np
import torch

from fedshield.data import (
    count_manifest,
    load_cifar10,
    partition_indices,
)
from fedshield.federation import NumPyFederatedClient, run_two_client_round
from fedshield.model import create_mobilenetv2, save_checkpoint
from fedshield.predictions import prediction_gallery
from fedshield.training import CifarDataset, evaluate, write_metrics


def git_commit() -> str:
    supplied = os.environ.get("FEDSHIELD_GIT_COMMIT")
    if supplied:
        return supplied
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "git-unavailable-in-container"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples-per-client", type=int, default=22500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--progress", action="store_true", help="Print validation accuracy after each round")
    parser.add_argument("--show-predictions", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.samples_per_client < 2 or args.epochs < 1:
        raise ValueError("rounds and epochs must be positive; samples-per-client must be at least 2")

    seed = 42
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path("data/cifar-10-batches-py")
    train, validation, test = load_cifar10(root)
    train_dataset = CifarDataset(*train)
    validation_dataset = CifarDataset(*validation)
    test_dataset = CifarDataset(*test)
    partitions = partition_indices(
        indices=np.arange(len(train_dataset)),
        client_count=2,
        seed=seed,
    )
    partitions = [
        partition[: args.samples_per_client]
        for partition in partitions
    ]

    manifest = count_manifest(partitions)
    write_metrics(
        "experiments/raw/partition_manifest.json",
        {"seed": seed,         "split": "iid",
        "mode": "pipeline-smoke",
        "rounds": args.rounds,
        "epochs_per_round": args.epochs,
        **manifest,
        },
    )

    global_model = create_mobilenetv2().to(device)
    clients = [
        NumPyFederatedClient(
            client_id=f"client-{number}",
            model=create_mobilenetv2().to(device),
            dataset=train_dataset,
            indices=partition,
            device=device,
            seed=seed + number,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=0.01,
        )
        for number, partition in enumerate(partitions)
    ]

    validation_metrics: dict[str, float] = {}
    test_metrics: dict[str, float] = {}
    commit = git_commit()
    for round_number in range(1, args.rounds + 1):
        _, _, client_metrics = run_two_client_round(global_model, clients)
        validation_metrics = evaluate(
            global_model,
            validation_dataset,
            batch_size=128,
            device=device,
        )
        test_metrics = evaluate(
            global_model,
            test_dataset,
            batch_size=128,
            device=device,
        )
        details = {}
        if args.show_predictions and round_number == args.rounds:
            models = {client.client_id: client.model for client in clients}
            for client, metrics in zip(clients, client_metrics, strict=True):
                metrics["validation_accuracy"] = evaluate(
                    client.model, validation_dataset, batch_size=128, device=device
                )["accuracy"]
            models["combined"] = global_model
            details["examples"] = prediction_gallery(validation_dataset, models, device)
        write_metrics(
            f"experiments/raw/round-{round_number}-metrics.json",
            {
                "run_id": "week4-fedavg-baseline",
                "git_commit": commit,
                "round": round_number,
                "seed": seed,
                "client_count": 2,
                "partition": "iid",
                "model": "MobileNetV2",
                "dataset": "CIFAR-10",
                "device": str(device),
                "client_metrics": client_metrics,
                **details,
                "validation": validation_metrics,
                "test": test_metrics,
            },
        )
        if args.progress:
            accuracy = validation_metrics["accuracy"]
            print(f"Round {round_number}/{args.rounds} | validation {accuracy:.2%}", flush=True)

    save_checkpoint(
        "experiments/raw/mobilenetv2-fedavg-final.pt",
        global_model,
        run_id="week4-fedavg-baseline",
        round_number=args.rounds,
        metrics={
            "validation_accuracy": validation_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],
        },
    )
    print(
        json.dumps(
            {
                "run_id": "week4-fedavg-baseline",
                "git_commit": commit,
                "rounds": args.rounds,
                "validation": validation_metrics,
                "test": test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
