"""Flower strategy adapter for plaintext, example-weighted aggregation."""

import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

from .core import ModelUpdate


class FlowerFedAvg:
    def __init__(self) -> None:
        # The coordinator already retains per-client metrics.
        self.strategy = FedAvg(fit_metrics_aggregation_fn=lambda metrics: {})

    def aggregate(self, round_number: int, updates: list[ModelUpdate]) -> list[np.ndarray]:
        results = [
            (
                None,  # In-process clients have no Flower ClientProxy.
                FitRes(
                    status=Status(Code.OK, "fit completed"),
                    parameters=ndarrays_to_parameters(update.parameters),
                    num_examples=update.examples,
                    metrics={"loss": update.loss},
                ),
            )
            for update in updates
        ]
        aggregated, _ = self.strategy.aggregate_fit(
            server_round=round_number, results=results, failures=[]
        )
        if aggregated is None:
            raise RuntimeError("Flower FedAvg did not return aggregated parameters")
        return parameters_to_ndarrays(aggregated)
