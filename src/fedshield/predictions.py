"""Compatibility imports for the original FedShield API."""

from .extensions.training.pytorch import (predict)
from .experiments.predictions import (CLASSES, prediction_gallery)

__all__ = [
    "predict",
    "CLASSES",
    "prediction_gallery",
]
