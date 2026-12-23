"""Assemble and run the local CIFAR-10 experiment."""

from dataclasses import asdict
from functools import partial
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .config import ExperimentConfig
from .core import RoundRequest, run_round
from .data import count_manifest, load_cifar10, partition_indices
from .federation import NumPyFederatedClient, SimulationRuntime
from .flower import FlowerFedAvg
from .model import create_mobilenetv2, model_parameters, save_checkpoint, set_model_parameters
from .predictions import predict, prediction_gallery
from .privacy import FixedNoiseTrainer
from .training import CifarDataset, evaluate, train_local, write_metrics


def build_runtime(config: ExperimentConfig, train: tuple[np.ndarray, np.ndarray], device: torch.device):
    images, labels = train
    partitions = partition_indices(np.arange(len(images)), config.client_count, config.seed)
    partitions = [part[:config.samples_per_client] for part in partitions]
    clients = [
        NumPyFederatedClient(
            client_id=f"client-{number}",
            model=create_mobilenetv2().to(device),
            dataset=CifarDataset(images[partition], labels[partition]),
            indices=np.arange(len(partition)),
            device=device,
            seed=config.seed + number,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            trainer=FixedNoiseTrainer(config.privacy) if config.privacy else train_local,
        )
        for number, partition in enumerate(partitions)
    ]
    return SimulationRuntime(clients), count_manifest(partitions)


def _print_progress(metrics: dict) -> None:
    accuracy = metrics["validation"]["accuracy"]
    print(f"Round {metrics['round']}/{metrics['rounds']} | validation {accuracy:.2%}", flush=True)
    for item in metrics["client_metrics"]:
        if "privacy" in item:
            report = item["privacy"]
            print(f"  {item['client_id']} | steps {report['steps']} | "
                  f"epsilon {report['epsilon']:.4f} at delta {report['delta']}", flush=True)


def run_simulation(
    config: ExperimentConfig,
    commit: str,
    output: Path,
    *,
    show_predictions: bool = False,
    progress: bool = False,
) -> dict:
    config.require_simulation()
    manifest_path = output / "partition_manifest.json"
    checkpoint = output / "mobilenetv2-fedavg-final.pt"
    if manifest_path.exists() or checkpoint.exists() or any(output.glob("round-*-metrics.json")):
        raise FileExistsError("Use a fresh --output-dir to preserve previous experiments")

    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, validation, test = load_cifar10(Path("data/cifar-10-batches-py"))
    validation_dataset = CifarDataset(*validation)
    test_dataset = CifarDataset(*test)
    global_model = create_mobilenetv2().to(device)
    runtime, manifest = build_runtime(config, train, device)
    del train
    aggregator = FlowerFedAvg()

    write_metrics(manifest_path, {
        "seed": config.seed,
        "split": config.partition,
        "mode": "simulation",
        "rounds": config.rounds,
        "epochs_per_round": config.epochs,
        **manifest,
    })
    metadata = {
        "run_id": f"fedavg-{uuid4().hex}",
        "git_commit": commit,
        "device": str(device),
        **asdict(config),
    }
    for number in range(1, config.rounds + 1):
        request = RoundRequest(number, model_parameters(global_model))
        result = run_round(request, runtime, aggregator)
        set_model_parameters(global_model, result.parameters)
        validation_metrics = evaluate(global_model, validation_dataset, batch_size=128, device=device)
        test_metrics = evaluate(global_model, test_dataset, batch_size=128, device=device)
        metrics = {
            **metadata,
            "round": number,
            "client_metrics": result.client_metrics,
            "validation": validation_metrics,
            "test": test_metrics,
        }
        if show_predictions and number == config.rounds:
            predictors = {client.client_id: client.predict for client in runtime.clients}
            for client, item in zip(runtime.clients, result.client_metrics, strict=True):
                item["validation_accuracy"] = client.validation_accuracy(validation_dataset)
            predictors["combined"] = partial(predict, global_model)
            metrics["examples"] = prediction_gallery(validation_dataset, predictors, device)
        write_metrics(output / f"round-{number}-metrics.json", metrics)
        if progress:
            _print_progress(metrics)

    save_checkpoint(
        checkpoint, global_model, run_id=metadata["run_id"], round_number=config.rounds,
        metrics={
            "validation_accuracy": validation_metrics["accuracy"],
            "test_accuracy": test_metrics["accuracy"],
        },
    )
    summary = {**metadata, "validation": validation_metrics, "test": test_metrics}
    if config.privacy:
        summary["accounting"] = {item["client_id"]: item["privacy"] for item in result.client_metrics}
    return summary
