"""Compatibility imports for the original FedShield API."""

from .extensions.datasets.cifar10 import (CifarDataset)
from .extensions.training.pytorch import (evaluate, make_optimizer, train_local)
from .experiments.metrics import (write_metrics)

__all__ = [
    "CifarDataset",
    "evaluate",
    "make_optimizer",
    "train_local",
    "write_metrics",
]
