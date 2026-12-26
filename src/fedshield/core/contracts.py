"""Ports implemented by installed participants, transports and strategies."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import numpy as np

from .types import ModelUpdate, RoundRequest

Dataset = TypeVar("Dataset")
Model = TypeVar("Model")


@dataclass(frozen=True)
class DataSplits(Generic[Dataset]):
    training_size: int
    make_subset: Callable[[np.ndarray], Dataset]
    validation: Dataset
    test: Dataset | None = None


@dataclass(frozen=True)
class DatasetProvider(Generic[Dataset]):
    name: str
    load: Callable[[bool], DataSplits[Dataset]]


@dataclass(frozen=True)
class ModelProvider(Generic[Model]):
    name: str
    create: Callable[[], Model]


class Participant(Protocol):
    def fit(self, request: RoundRequest) -> ModelUpdate: ...


class Trainer(Protocol):
    """An installed training strategy, with state scoped to one participant."""

    def __call__(self, *, model, dataset, indices, epochs: int, batch_size: int,
                 learning_rate: float, seed: int, device) -> dict: ...


class Runtime(Protocol):
    @property
    def client_ids(self) -> tuple[str, ...]: ...

    def collect(self, request: RoundRequest) -> list[ModelUpdate]: ...


class Aggregator(Protocol):
    def aggregate(self, round_number: int, updates: list[ModelUpdate]) -> list[np.ndarray]: ...
