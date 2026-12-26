"""Compatibility imports for the original FedShield API."""

from .core.contracts import (DataSplits, DatasetProvider, ModelProvider)
from .extensions.models.mobilenet import (MOBILENET, create_mobilenetv2)
from .extensions.datasets.cifar10 import (CIFAR10, load_cifar10)

__all__ = [
    "DataSplits",
    "DatasetProvider",
    "ModelProvider",
    "MOBILENET",
    "create_mobilenetv2",
    "CIFAR10",
    "load_cifar10",
]
