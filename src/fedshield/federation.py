"""Compatibility entry point for the original local training API."""

import numpy as np
import torch

from .core import RoundRequest, run_round
from .extensions.aggregation.fedavg import FlowerFedAvg
from .extensions.models.pytorch import model_parameters, set_model_parameters
from .extensions.runtimes.simulation import SimulationRuntime
from .extensions.training.client import NumPyFederatedClient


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
