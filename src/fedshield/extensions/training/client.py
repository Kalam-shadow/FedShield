"""Local PyTorch participant."""

from __future__ import annotations

import numpy as np
import torch

from fedshield.core import ModelUpdate, RoundRequest, Trainer
from fedshield.extensions.models.pytorch import model_parameters, set_model_parameters
from .pytorch import evaluate, predict, train_local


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
