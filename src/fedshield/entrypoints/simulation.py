"""Assemble and run a local classification experiment."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from fedshield.config import ExperimentConfig, FixedNoise
from fedshield.core import Aggregator, RoundRequest, Trainer, run_round
from fedshield.core.contracts import DataSplits, DatasetProvider, ModelProvider
from fedshield.extensions.datasets.partition import count_manifest, partition_indices
from fedshield.extensions.datasets.cifar10 import CIFAR10
from fedshield.extensions.models.mobilenet import MOBILENET
from fedshield.extensions.models.pytorch import model_parameters, save_checkpoint, set_model_parameters
from fedshield.extensions.training.client import NumPyFederatedClient
from fedshield.extensions.training.pytorch import evaluate, predict, train_local
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.privacy.opacus import FixedNoiseTrainer, FixedSchedule
from fedshield.extensions.runtimes.simulation import SimulationRuntime
from fedshield.experiments.metrics import write_metrics
from fedshield.experiments.predictions import prediction_gallery


@dataclass(frozen=True)
class Strategies:
    """Trusted local factories. No import paths are read from configuration."""

    aggregator: Callable[[], Aggregator] = FlowerFedAvg
    plain: Trainer = train_local
    private: Callable[[FixedNoise, FixedSchedule], Trainer] = FixedNoiseTrainer

    def trainer(self, config: ExperimentConfig, size: int) -> Trainer:
        if config.privacy is None:
            return self.plain
        batches = math.ceil(size / config.batch_size)
        schedule = FixedSchedule(1 / batches, batches * config.epochs, config.rounds)
        return self.private(config.privacy, schedule)


def build_runtime(config: ExperimentConfig, data: DataSplits, device: torch.device,
                  model_provider: ModelProvider, strategies: Strategies = Strategies()):
    partitions = partition_indices(np.arange(data.training_size), config.client_count, config.seed)
    partitions = [part[:config.samples_per_client] for part in partitions]
    clients = []
    for number, partition in enumerate(partitions):
        dataset = data.make_subset(partition)
        if len(dataset) != len(partition):
            raise ValueError("provider returned the wrong client sample count")
        clients.append(NumPyFederatedClient(
            client_id=f"client-{number}",
            model=model_provider.create().to(device),
            dataset=dataset,
            indices=np.arange(len(partition)),
            device=device,
            seed=config.seed + number,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            trainer=strategies.trainer(config, len(partition)),
        ))
    return SimulationRuntime(clients), count_manifest(partitions)


def _print_progress(metrics: dict) -> None:
    accuracy = metrics["validation"]["accuracy"]
    print(f"Round {metrics['round']}/{metrics['rounds']} | validation {accuracy:.2%}", flush=True)
    for item in metrics["client_metrics"]:
        if "privacy" in item:
            report = item["privacy"]
            print(f"  {item['client_id']} | steps {report['steps']} | "
                  f"epsilon {report['epsilon']:.4f} at delta {report['delta']}", flush=True)


def _output_paths(output: Path, model_provider: ModelProvider) -> tuple[Path, Path]:
    manifest = output / "partition_manifest.json"
    if manifest.exists() or any(output.glob("*-fedavg-final.pt")) or any(output.glob("round-*-metrics.json")):
        raise FileExistsError("Use a fresh --output-dir to preserve previous experiments")
    filename = "mobilenetv2-fedavg-final.pt" if model_provider is MOBILENET else "model-fedavg-final.pt"
    return manifest, output / filename


def _evaluation_sets(data: DataSplits, evaluate_test: bool) -> dict:
    splits = {"validation": data.validation}
    if evaluate_test:
        if data.test is None:
            raise ValueError("provider did not supply the requested test split")
        splits["test"] = data.test
    return splits


def run_simulation(
    config: ExperimentConfig,
    commit: str,
    output: Path,
    *,
    show_predictions: bool = False,
    progress: bool = False,
    evaluate_test: bool = True,
    dataset_provider: DatasetProvider = CIFAR10,
    model_provider: ModelProvider = MOBILENET,
    strategies: Strategies = Strategies(),
) -> dict:
    config.require_providers(dataset_provider.name, model_provider.name)
    manifest_path, checkpoint = _output_paths(output, model_provider)
    if show_predictions and dataset_provider is not CIFAR10:
        raise ValueError("the prediction gallery requires the built-in CIFAR-10 provider")

    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = dataset_provider.load(evaluate_test)
    config.require_capacity(data.training_size)
    evaluation_sets = _evaluation_sets(data, evaluate_test)
    validation_dataset = data.validation
    global_model = model_provider.create().to(device)
    runtime, manifest = build_runtime(config, data, device, model_provider, strategies)
    if len({id(global_model), *(id(c.model) for c in runtime.clients)}) != config.client_count + 1:
        raise ValueError("model provider must create a fresh model for each participant")
    del data
    aggregator = strategies.aggregator()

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
        evaluation = {
            split: evaluate(global_model, dataset, batch_size=128, device=device)
            for split, dataset in evaluation_sets.items()
        }
        metrics = {
            **metadata,
            "round": number,
            "client_metrics": result.client_metrics,
            **evaluation,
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
        metrics={f"{split}_accuracy": values["accuracy"] for split, values in evaluation.items()},
    )
    summary = {**metadata, **evaluation}
    if config.privacy:
        summary["accounting"] = {item["client_id"]: item["privacy"] for item in result.client_metrics}
    return summary
