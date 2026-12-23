"""MobileNetV2 model construction and parameter serialization."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from opacus.validators import ModuleValidator
from torchvision import models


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


def model_parameters(model: torch.nn.Module) -> list[np.ndarray]:
    return [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]


def set_model_parameters(model: torch.nn.Module, parameters: list[np.ndarray]) -> None:
    state = model.state_dict()
    names = list(state.keys())
    if len(parameters) != len(names):
        raise ValueError(
            f"state-dict parameter count mismatch: expected {len(names)}, got {len(parameters)}"
        )

    restored: OrderedDict[str, torch.Tensor] = OrderedDict()
    for name, parameter in zip(names, parameters, strict=True):
        array = np.asarray(parameter)
        target = state[name]
        if array.shape != tuple(target.shape):
            raise ValueError(
                f"{name}: shape mismatch; expected {tuple(target.shape)}, got {array.shape}"
            )
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"{name}: unsupported dtype {array.dtype}; expected floating point")
        if not np.isfinite(array).all():
            raise ValueError(f"{name}: non-finite values are not allowed")
        restored[name] = torch.tensor(array, dtype=target.dtype)
    model.load_state_dict(restored, strict=True)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    run_id: str,
    round_number: int,
    metrics: dict[str, float],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_id": run_id,
            "round": round_number,
            "model_state": model.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path, model: torch.nn.Module) -> dict[str, object]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return checkpoint
