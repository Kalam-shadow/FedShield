"""Small CPU forward-pass benchmark for the two G1 model candidates."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from opacus.validators import ModuleValidator
from torchvision import models

from fedshield.extensions.datasets.cifar10 import load_cifar10_batch


def build_model(name: str) -> torch.nn.Module:
    if name == "ResNet-18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 10)
    elif name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features,
            10,
        )
    else:
        raise ValueError(f"unsupported pilot model: {name}")
    model.eval()
    return model


def main() -> None:
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    archive_batch = "data/cifar-10-batches-py/data_batch_1"
    if not Path(archive_batch).is_file():
        batch = torch.randn(8, 3, 32, 32)
        source = "synthetic-random-input"
    else:
        data, _ = load_cifar10_batch(archive_batch)
        tensors = data[:8].reshape(-1, 3, 32, 32)
        batch = torch.from_numpy(tensors).float().div_(255)
        source = "official-CIFAR-10-data_batch_1"

    for name in ("ResNet-18", "MobileNetV2"):
        model = build_model(name)
        fixed_model = ModuleValidator.fix(model)
        fixed_model.train()
        validation_errors = ModuleValidator.validate(fixed_model, strict=False)
        if validation_errors:
            raise RuntimeError(
                f"{name} remains incompatible with Opacus after ModuleValidator.fix: "
                f"{validation_errors}"
            )
        fixed_model.eval()

        parameter_count = sum(
            parameter.numel() for parameter in fixed_model.parameters()
        )
        parameter_mib = sum(
            parameter.numel() * parameter.element_size()
            for parameter in fixed_model.parameters()
        ) / (1024**2)

        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(3):
                output = fixed_model(batch)
        elapsed_seconds = (time.perf_counter() - start) / 3

        print(
            f"{name}: parameters={parameter_count:,}; "
            f"parameters_MiB={parameter_mib:.2f}; "
            f"batch=8; mean_forward_seconds={elapsed_seconds:.4f}; "
            f"output_shape={tuple(output.shape)}; input_source={source}; "
            f"Opacus_validation=passed_after_GroupNorm_replacement"
        )


if __name__ == "__main__":
    main()
