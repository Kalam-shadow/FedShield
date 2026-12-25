"""One-host, plaintext Flower compatibility experiment with synthetic updates."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Protocol

import numpy as np
from flwr.client import NumPyClient
from flwr.common import Code, FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import Server
from flwr.server.client_manager import ClientManager
from flwr.server.history import History
from flwr.server.server import fit_clients

from .core import ModelUpdate, RoundRequest, run_round
from .flower import FlowerFedAvg

CLIENTS = ("client-0", "client-1")
PORT = 8080
TIMEOUT = 45
MAX_BYTES = 1024 * 1024
ROUNDS = 2


class Participant(Protocol):
    def fit(self, request: RoundRequest) -> ModelUpdate: ...


@dataclass
class FlowerRuntime:
    manager: ClientManager
    client_ids: tuple[str, ...] = CLIENTS
    timeout: int = TIMEOUT

    def collect(self, request: RoundRequest) -> list[ModelUpdate]:
        if not self.manager.wait_for(len(self.client_ids), timeout=self.timeout):
            raise TimeoutError("incomplete Flower cohort")
        peers = self.manager.all().copy()
        if len(peers) != len(self.client_ids):
            raise ValueError("unexpected Flower cohort size")
        instruction = FitIns(ndarrays_to_parameters(request.parameters), {"round": request.number})
        replies, failures = fit_clients(
            client_instructions=[(peer, instruction) for peer in peers.values()],
            max_workers=len(peers), timeout=self.timeout, group_id=request.number,
        )
        if failures or len(replies) != len(peers):
            raise RuntimeError("incomplete Flower round")
        updates = []
        for _, reply in replies:
            metrics = reply.metrics
            if (reply.status.code != Code.OK or set(metrics) != {"client_id", "round", "seconds"}
                    or type(metrics["round"]) is not int or not isinstance(metrics["client_id"], str)
                    or type(metrics["seconds"]) is not float or not isfinite(metrics["seconds"])
                    or metrics["seconds"] < 0):
                raise ValueError("invalid Flower response")
            updates.append(ModelUpdate(
                metrics["client_id"], metrics["round"], parameters_to_ndarrays(reply.parameters),
                reply.num_examples, None, metrics["seconds"],
            ))
        return updates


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


class FlowerClient(NumPyClient):
    def __init__(self, participant: Participant):
        self.participant = participant
        self.next_round = 1

    def fit(self, parameters, config):
        number = config.get("round")
        if type(number) is not int or number != self.next_round:
            raise ValueError("out-of-sequence request")
        update = self.participant.fit(RoundRequest(number, parameters))
        if update.privacy is not None:
            raise ValueError("the fixture transport does not support private training")
        self.next_round += 1
        return update.parameters, update.examples, {
            "round": update.round_number, "client_id": update.client_id,
            "seconds": update.duration_seconds,
        }


def initial_parameters():
    return [np.array([0.0, -1.0], dtype=np.float32)]


class FixtureServer(Server):
    def fit(self, num_rounds, timeout):
        start = monotonic()
        runtime = FlowerRuntime(self.client_manager(), timeout=timeout or TIMEOUT)
        parameters = initial_parameters()
        history = History()
        for number in range(1, num_rounds + 1):
            result = run_round(RoundRequest(number, parameters), runtime, FlowerFedAvg())
            parameters = result.parameters
            np.testing.assert_array_equal(parameters[0], initial_parameters()[0] + 2.5 * number)
            history.add_metrics_distributed_fit(number, {"clients": len(result.client_metrics)})
            print(f"Verified Flower round {number} with both clients", flush=True)
        return history, monotonic() - start
