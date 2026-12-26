"""Check CUDA and one Opacus MobileNetV2 step on synthetic inputs only."""

import json

import numpy as np
import torch
from torch.utils.data import TensorDataset

from fedshield.config import FixedNoise, seed_everything
from fedshield.extensions.models.mobilenet import create_mobilenetv2
from fedshield.extensions.privacy.opacus import FixedNoiseTrainer


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required. Check --gpus all and the CUDA image.")
    seed_everything(42)
    device = torch.device("cuda")
    matrix = torch.ones((2, 2), device=device)
    torch.testing.assert_close(matrix @ matrix, 2 * matrix)

    # A full draw guarantees a nonempty backward pass. No study data or budget.
    dataset = TensorDataset(torch.rand(4, 3, 32, 32), torch.arange(4))
    model = create_mobilenetv2().to(device)
    before = next(model.parameters()).detach().clone()
    trainer = FixedNoiseTrainer(FixedNoise(1.0, 1.0, 1e-5))
    result = trainer(
        model=model, dataset=dataset, indices=np.arange(4), epochs=1,
        batch_size=4, learning_rate=0.01, seed=42, device=device,
    )
    if trainer.steps != 1 or torch.equal(before, next(model.parameters())):
        raise RuntimeError("expected one optimizer update")
    if not all(p.is_cuda and torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("expected finite model parameters on CUDA")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "opacus": result["privacy"]["opacus_version"],
        "synthetic_steps": trainer.steps, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }))


if __name__ == "__main__":
    main()
