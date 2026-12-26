"""Flower compatibility transport. The caller owns round policy and aggregation."""

from dataclasses import dataclass
from math import isfinite

from flwr.client import NumPyClient
from flwr.common import Code, FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_manager import ClientManager
from flwr.server.server import fit_clients

from fedshield.core import ModelUpdate, Participant, RoundRequest


@dataclass
class FlowerRuntime:
    manager: ClientManager
    client_ids: tuple[str, ...]
    timeout: int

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
