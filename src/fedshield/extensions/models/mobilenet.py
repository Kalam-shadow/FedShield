"""The approved Opacus-compatible classifier."""

import torch
from opacus.validators import ModuleValidator
from torchvision import models

from fedshield.core.contracts import ModelProvider


def create_mobilenetv2() -> torch.nn.Module:
    model = models.mobilenet_v2(weights=None)
    # Opacus backward hooks require out-of-place activations. Match both arms.
    for layer in model.modules():
        if isinstance(layer, torch.nn.ReLU6):
            layer.inplace = False
    model.classifier[-1] = torch.nn.Linear(
        model.classifier[-1].in_features,
        10,
    )
    return ModuleValidator.fix(model)


MOBILENET = ModelProvider("MobileNetV2", lambda: create_mobilenetv2())
