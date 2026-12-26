"""Compatibility imports and fixture defaults for the original process check."""

from .entrypoints.fixture import (
    CLIENTS, MAX_BYTES, PORT, ROUNDS, TIMEOUT, Fixture, FixtureServer, initial_parameters,
)
from .extensions.runtimes.flower import FlowerClient, FlowerRuntime as _FlowerRuntime

__all__ = [
    "CLIENTS", "MAX_BYTES", "PORT", "ROUNDS", "TIMEOUT", "Fixture", "FixtureServer",
    "initial_parameters", "FlowerClient", "FlowerRuntime",
]


class FlowerRuntime(_FlowerRuntime):
    def __init__(self, manager, client_ids=CLIENTS, timeout=TIMEOUT):
        super().__init__(manager, client_ids, timeout)
