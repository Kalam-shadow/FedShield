"""Two-client FedAvg simulation using the pinned Flower strategy primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from flwr.common import (
    Code,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedAvg

from .model import model_parameters, set_model_parameters
from .training import evaluate, train_local


@dataclass(frozen=True)
class FitResult:
    parameters: list[np.ndarray]
    examples: int
    loss: float
    duration_seconds: float


class NumPyFederatedClient:
    def __init__(
        self,
        client_id: str,
        model: torch.nn.Module,
        dataset,
        indices: np.ndarray,
        device: torch.device,
        seed: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
    ) -> None:
        self.client_id = client_id
        self.model = model
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.device = device
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

    def get_parameters(self) -> list[np.ndarray]:
        return model_parameters(self.model)

    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        set_model_parameters(self.model, parameters)

    def fit(self, parameters: list[np.ndarray]) -> FitResult:
        self.set_parameters(parameters)
        metrics = train_local(
            model=self.model,
            dataset=self.dataset,
            indices=self.indices,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            seed=self.seed,
            device=self.device,
        )
        return FitResult(
            parameters=self.get_parameters(),
            examples=len(self.indices),
            loss=metrics["loss"],
            duration_seconds=metrics["duration_seconds"],
        )

    def evaluate(self, parameters: list[np.ndarray], dataset) -> dict[str, float]:
        self.set_parameters(parameters)
        return evaluate(
            model=self.model,
            dataset=dataset,
            batch_size=self.batch_size,
            device=self.device,
        )


def run_two_client_round(
    global_model: torch.nn.Module,
    clients: list[NumPyFederatedClient],
) -> tuple[list[np.ndarray], dict[str, float], list[dict[str, float]]]:
    initial = model_parameters(global_model)
    fit_results: list[tuple[object, FitRes]] = []
    client_metrics: list[dict[str, float]] = []

    for client in clients:
        result = client.fit(initial)
        client_metrics.append(
            {
                "client_id": float(client.client_id[-1]),
                "examples": float(result.examples),
                "loss": result.loss,
                "duration_seconds": result.duration_seconds,
            }
        )
        fit_results.append(
            (
                None,
                FitRes(
                    status=Status(Code.OK, "fit completed"),
                    parameters=ndarrays_to_parameters(result.parameters),
                    num_examples=result.examples,
                    metrics={"loss": result.loss},
                ),
            )
        )

    def aggregate_fit_metrics(
        metrics: list[tuple[int, dict[str, bool | bytes | float | int | str]]],
    ) -> dict[str, bool | bytes | float | int | str]:
        weighted_loss = sum(
            num_examples * float(values["loss"])
            for num_examples, values in metrics
        )
        total_examples = sum(num_examples for num_examples, _ in metrics)
        return {
            "loss": weighted_loss / total_examples if total_examples else 0.0,
        }

    aggregated, _ = FedAvg(
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
    ).aggregate_fit(
        server_round=1,
        results=fit_results,
        failures=[],
    )
    if aggregated is None:
        raise RuntimeError("Flower FedAvg did not return aggregated parameters")
    aggregated_arrays = parameters_to_ndarrays(aggregated)
    set_model_parameters(global_model, aggregated_arrays)
    return aggregated_arrays, {"fitted_clients": float(len(clients))}, client_metrics
