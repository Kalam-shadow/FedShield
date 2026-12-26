"""Public two-vector fixture and bounded one-host settings."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from flwr.server import Server
from flwr.server.history import History

from fedshield.core import ModelUpdate, RoundRequest, run_round
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.runtimes.flower import FlowerRuntime

CLIENTS = ("client-0", "client-1")
PORT = 8080
TIMEOUT = 45
MAX_BYTES = 1024 * 1024
ROUNDS = 2


@dataclass
class Fixture:
    """Public arithmetic only. Different weights make unweighted averaging detectable."""

    client_id: str

    def fit(self, request: RoundRequest) -> ModelUpdate:
        index = CLIENTS.index(self.client_id)
        increment = (1, 3)[index]
        return ModelUpdate(self.client_id, request.number,
                           [array + increment for array in request.parameters],
                           (1, 3)[index], None, 0.0)


def initial_parameters():
    return [np.array([0.0, -1.0], dtype=np.float32)]


class FixtureServer(Server):
    def fit(self, num_rounds, timeout):
        start = monotonic()
        runtime = FlowerRuntime(self.client_manager(), CLIENTS, timeout=timeout or TIMEOUT)
        parameters = initial_parameters()
        history = History()
        for number in range(1, num_rounds + 1):
            result = run_round(RoundRequest(number, parameters), runtime, FlowerFedAvg())
            parameters = result.parameters
            np.testing.assert_array_equal(parameters[0], initial_parameters()[0] + 2.5 * number)
            history.add_metrics_distributed_fit(number, {"clients": len(result.client_metrics)})
            print(f"Verified Flower round {number} with both clients", flush=True)
        return history, monotonic() - start
