"""Local CIFAR-10 training, evaluation and structured run metrics."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


class CifarDataset(Dataset):
    def __init__(self, data: np.ndarray, labels: np.ndarray) -> None:
        if len(data) != len(labels):
            raise ValueError("CIFAR-10 data and label counts differ")
        self.data = np.asarray(data, dtype=np.uint8)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(
            self.data[index].reshape(3, 32, 32).copy()
        ).float().div_(255)
        return image, torch.tensor(self.labels[index], dtype=torch.long)


def evaluate(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    correct = 0
    examples = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * len(targets)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            examples += len(targets)
    if examples == 0:
        raise ValueError("evaluation dataset is empty")
    return {
        "loss": total_loss / examples,
        "accuracy": correct / examples,
        "examples": float(examples),
    }


def make_optimizer(model: torch.nn.Module, learning_rate: float) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)


def train_local(
    model: torch.nn.Module,
    dataset: Dataset,
    indices: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
    *,
    optimizer: torch.optim.SGD | None = None,
) -> dict[str, float]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs and batch_size must be positive; learning_rate must be > 0")

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    subset = Subset(dataset, np.asarray(indices, dtype=np.int64).tolist())
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    criterion = torch.nn.CrossEntropyLoss()
    model.to(device)
    if optimizer is None:
        optimizer = make_optimizer(model, learning_rate)
    model.train()
    started = time.perf_counter()
    total_loss = 0.0
    processed = 0
    for _ in range(epochs):
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)
            processed += len(targets)
    return {
        "loss": total_loss / max(processed, 1),
        "examples": float(processed),
        "duration_seconds": time.perf_counter() - started,
    }


def write_metrics(path: str | Path, metrics: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
