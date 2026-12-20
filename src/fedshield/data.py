"""Deterministic CIFAR-10 split and client-partition utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import numpy as np


@dataclass(frozen=True)
class Cifar10Split:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    test_size: int


def verify_split_indices(
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray | None = None,
) -> None:
    groups = [train_indices, validation_indices]
    if test_indices is not None:
        groups.append(test_indices)
    combined = np.concatenate(groups)
    if len(combined) != len(np.unique(combined)):
        raise ValueError("train, validation, and test indices must not overlap")


def make_cifar10_split(
    train_size: int = 45_000,
    validation_size: int = 5_000,
    test_size: int = 10_000,
    seed: int = 42,
) -> Cifar10Split:
    if train_size < 1 or validation_size < 1 or test_size < 1:
        raise ValueError("all split sizes must be positive")
    if train_size + validation_size != 50_000:
        raise ValueError("CIFAR-10 split must partition all 50,000 training examples")

    indices = np.arange(50_000)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    train_indices = indices[:train_size]
    validation_indices = indices[train_size : train_size + validation_size]
    test_indices = np.arange(50_000, 50_000 + test_size)
    verify_split_indices(train_indices, validation_indices, test_indices)
    return Cifar10Split(
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        test_size=test_size,
    )


def partition_indices(indices: np.ndarray, client_count: int, seed: int) -> list[np.ndarray]:
    if client_count < 2:
        raise ValueError("client_count must be at least 2")
    if len(indices) == 0:
        raise ValueError("indices must not be empty")

    shuffled = np.array(indices, copy=True)
    np.random.default_rng(seed).shuffle(shuffled)
    return [
        partition
        for partition in np.array_split(shuffled, client_count)
        if len(partition) > 0
    ]


def count_manifest(partitions: list[np.ndarray]) -> dict[str, int | list[int]]:
    counts = [len(partition) for partition in partitions]
    if sum(counts) == 0:
        raise ValueError("partitions must contain at least one example")
    return {"client_count": len(counts), "sample_counts": counts, "total": sum(counts)}


def load_cifar10_batch(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with Path(path).open("rb") as batch_file:
        batch = pickle.load(batch_file, encoding="bytes")
    data = batch[b"data"]
    labels = batch[b"labels"]
    return np.asarray(data, dtype=np.uint8), np.asarray(labels, dtype=np.int64)


def load_cifar10(
    root: str | Path,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    root = Path(root)
    train_data: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    for number in range(1, 6):
        data, labels = load_cifar10_batch(root / f"data_batch_{number}")
        train_data.append(data)
        train_labels.append(labels)
    test_data, test_labels = load_cifar10_batch(root / "test_batch")

    split = make_cifar10_split(seed=42)
    all_train_data = np.concatenate(train_data)
    all_train_labels = np.concatenate(train_labels)
    train_data_out = all_train_data[split.train_indices]
    train_labels_out = all_train_labels[split.train_indices]
    validation_data = all_train_data[split.validation_indices]
    validation_labels = all_train_labels[split.validation_indices]

    return (
        (train_data_out, train_labels_out),
        (validation_data, validation_labels),
        (test_data, test_labels),
    )
