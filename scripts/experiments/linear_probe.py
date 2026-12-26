"""Exploratory arm: DP-train only a linear head on frozen, ImageNet-pretrained features.

The MobileNetV2 reference is unchanged. This assumes the ImageNet weights are
public and independent of the private records; that needs owner approval before
any result is used as gate evidence. Validation only, never the test split.
"""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from torchvision import models

from fedshield.config import ExperimentConfig, FixedNoise
from fedshield.core.contracts import DataSplits, DatasetProvider, ModelProvider
from fedshield.entrypoints.simulation import run_simulation
from fedshield.extensions.datasets.cifar10 import CIFAR10
from fedshield.experiments.comparison import verify_fixed_budgets
from fedshield.experiments.metrics import write_metrics

FEATURES, CLASSES = 1280, 10
# Same sampling rate (1/32) and 320 steps as configs/g4-cohort.yaml, so epsilon matches.
SIGMAS = {2: 1.485, 4: 1.011, 8: 0.751}
V2_WEIGHTS = models.MobileNet_V2_Weights.IMAGENET1K_V2
V2_TRANSFORM = V2_WEIGHTS.transforms()
HEAD = ModelProvider("LinearHead", lambda: torch.nn.Linear(FEATURES, CLASSES))


def backbone(weights: Path | None, device) -> torch.nn.Module:
    model = models.mobilenet_v2(weights=None)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier = torch.nn.Identity()
    # eval(): BatchNorm uses fixed public statistics, so no record affects another.
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def extract(net, dataset, device, batch: int = 128) -> TensorDataset:
    features, labels = [], []
    for images, targets in torch.utils.data.DataLoader(dataset, batch_size=batch):
        output = net(V2_TRANSFORM(images.to(device)))
        # Per-record scaling: depends on no other record.
        features.append(torch.nn.functional.normalize(output, dim=1).cpu())
        labels.append(targets)
    return TensorDataset(torch.cat(features), torch.cat(labels))


def feature_provider(net, device, source: DatasetProvider = CIFAR10) -> DatasetProvider:
    def load(include_test: bool) -> DataSplits:
        if include_test:
            raise ValueError("the exploratory arm never reads the test split")
        data = source.load(False)
        return DataSplits(
            data.training_size,
            lambda indices: extract(net, data.make_subset(indices), device),
            extract(net, data.validation, device))

    return DatasetProvider(f"{source.name}-features", load)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[45, 46, 47])
    parser.add_argument("--commit", default="uncommitted")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    base = ExperimentConfig(
        seed=args.seeds[0], client_count=2, rounds=10, dataset=f"{CIFAR10.name}-features",
        model=HEAD.name, partition="iid", epochs=1, batch_size=64,
        learning_rate=args.learning_rate, samples_per_client=2048)
    arms = {"plain": None} | {
        f"eps{cap}": FixedNoise(1.0, sigma, 1e-5) for cap, sigma in SIGMAS.items()}
    # Refuse to start if any schedule exceeds its epsilon cap.
    verify_fixed_budgets(
        {name: replace(base, privacy=privacy) for name, privacy in arms.items()},
        {sigma: cap for cap, sigma in SIGMAS.items()})
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA required. Check GPU access and the PyTorch build before training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    provider = feature_provider(backbone(args.weights, device), device)
    rows = []
    for seed in args.seeds:
        for name, privacy in arms.items():
            result = run_simulation(
                replace(base, seed=seed, privacy=privacy), args.commit,
                args.output / f"seed-{seed}-{name}", evaluate_test=False,
                dataset_provider=provider, model_provider=HEAD)
            row = {"seed": seed, "arm": name, **result["validation"]}
            rows.append(row)
            print(f"seed {seed} | {name:5} | accuracy {row['accuracy']:.2%} "
                  f"| loss {row['loss']:.4f}", flush=True)
    write_metrics(args.output / "summary.json", {
        "weights": V2_WEIGHTS.name, "weights_sha256": weights_sha256,
        "preprocessing": "IMAGENET1K_V2", "learning_rate": args.learning_rate, "rows": rows})


if __name__ == "__main__":
    main()
