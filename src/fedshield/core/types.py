"""Messages exchanged during synchronous rounds."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoundRequest:
    number: int
    parameters: list[np.ndarray]


@dataclass(frozen=True)
class ModelUpdate:
    client_id: str
    round_number: int
    parameters: list[np.ndarray]
    examples: int
    loss: float | None
    duration_seconds: float
    privacy: dict[str, object] | None = None


@dataclass(frozen=True)
class RoundResult:
    parameters: list[np.ndarray]
    client_metrics: list[dict[str, object]]
