"""Deterministic IID partitioning and count-only manifests."""

import numpy as np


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
