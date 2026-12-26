"""Local PyTorch participant and sequential simulation runtime."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .core import ModelUpdate, RoundRequest, Trainer, run_round
from .flower import FlowerFedAvg
from .model import model_parameters, set_model_parameters
from .predictions import predict
from .training import evaluate, train_local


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
        trainer: Trainer = train_local,
    ) -> None:
        self.trainer = trainer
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

    def fit(self, request: RoundRequest) -> ModelUpdate:
        self.set_parameters(request.parameters)
        metrics = self.trainer(
            model=self.model,
            dataset=self.dataset,
            indices=self.indices,
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            seed=self.seed,
            device=self.device,
        )
        return ModelUpdate(
            client_id=self.client_id,
            round_number=request.number,
            parameters=self.get_parameters(),
            examples=len(self.indices),
            loss=metrics.get("loss"),
            privacy=metrics.get("privacy"),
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

    def validation_accuracy(self, dataset) -> float:
        return evaluate(self.model, dataset, batch_size=128, device=self.device)["accuracy"]

    def predict(self, inputs: torch.Tensor):
        return predict(self.model, inputs)


@dataclass
class SimulationRuntime:
    clients: list[NumPyFederatedClient]

    @property
    def client_ids(self) -> tuple[str, ...]:
        return tuple(client.client_id for client in self.clients)

    def collect(self, request: RoundRequest) -> list[ModelUpdate]:
        return [client.fit(request) for client in self.clients]


def run_two_client_round(
    global_model: torch.nn.Module,
    clients: list[NumPyFederatedClient],
) -> tuple[list[np.ndarray], dict[str, int], list[dict[str, object]]]:
    """Compatibility entry point for a single local round."""
    result = run_round(
        RoundRequest(1, model_parameters(global_model)), SimulationRuntime(clients), FlowerFedAvg()
    )
    set_model_parameters(global_model, result.parameters)
    return result.parameters, {"fitted_clients": len(clients)}, result.client_metrics
