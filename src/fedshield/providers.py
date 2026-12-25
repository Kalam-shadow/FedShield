"""Trusted, in-process factories for supervised classification experiments."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch import nn
from torch.utils.data import Dataset

from .data import load_cifar10
from .model import create_mobilenetv2
from .training import CifarDataset


@dataclass(frozen=True)
class DataSplits:
    training_size: int
    make_subset: Callable[[np.ndarray], Dataset]
    validation: Dataset
    test: Dataset | None = None


@dataclass(frozen=True)
class DatasetProvider:
    name: str
    load: Callable[[bool], DataSplits]


@dataclass(frozen=True)
class ModelProvider:
    name: str
    create: Callable[[], nn.Module]


def _load_cifar(include_test: bool) -> DataSplits:
    (images, labels), validation, test = load_cifar10(Path("data/cifar-10-batches-py"))

    def make_subset(indices: np.ndarray) -> CifarDataset:
        return CifarDataset(images[indices], labels[indices])

    return DataSplits(len(images), make_subset, CifarDataset(*validation),
                      CifarDataset(*test) if include_test else None)


CIFAR10 = DatasetProvider("CIFAR-10", _load_cifar)
MOBILENET = ModelProvider("MobileNetV2", lambda: create_mobilenetv2())
