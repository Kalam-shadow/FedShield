"""Compatibility imports for the original FedShield API."""

from .extensions.datasets.cifar10 import (Cifar10Split, verify_split_indices, make_cifar10_split, load_cifar10_batch, load_cifar10)
from .extensions.datasets.partition import (partition_indices, count_manifest)

__all__ = [
    "Cifar10Split",
    "verify_split_indices",
    "make_cifar10_split",
    "load_cifar10_batch",
    "load_cifar10",
    "partition_indices",
    "count_manifest",
]
