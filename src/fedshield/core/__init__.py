"""Public round API, compatible with the former fedshield.core module."""

from .contracts import Aggregator, Participant, Runtime, Trainer
from .coordinator import run_round
from .exceptions import InvalidRound
from .types import ModelUpdate, RoundRequest, RoundResult

__all__ = [
    "Aggregator", "InvalidRound", "ModelUpdate", "Participant", "RoundRequest",
    "RoundResult", "Runtime", "Trainer", "run_round",
]
