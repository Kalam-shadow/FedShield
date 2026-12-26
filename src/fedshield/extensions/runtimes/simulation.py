"""Collect local participant responses in sequence."""

from dataclasses import dataclass

from fedshield.core import ModelUpdate, RoundRequest
from fedshield.core.contracts import Participant


@dataclass
class SimulationRuntime:
    clients: list[Participant]

    @property
    def client_ids(self) -> tuple[str, ...]:
        return tuple(client.client_id for client in self.clients)

    def collect(self, request: RoundRequest) -> list[ModelUpdate]:
        return [client.fit(request) for client in self.clients]
