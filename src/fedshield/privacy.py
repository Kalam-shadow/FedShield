"""Compatibility imports for the original FedShield API."""

from .extensions.privacy.opacus import (FixedSchedule, FixedNoiseTrainer, _private_step)

__all__ = [
    "FixedSchedule",
    "FixedNoiseTrainer",
    "_private_step",
]
