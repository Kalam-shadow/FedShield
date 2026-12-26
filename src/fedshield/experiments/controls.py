"""Predeclared sample blocks for the plain learning controls."""

import numpy as np

ARMS = ("fed-repeat", "fed-fresh", "solo", "pooled", "central", "central-fresh")
RATE = 0.003


def chunks(parts, arm, block):
    start = (block - 1) * 512 if arm.endswith("-fresh") else 0
    groups = [p[start:start + 512] for p in parts]
    if len(groups) != 2 or any(len(g) != 512 for g in groups):
        raise ValueError("expected two complete chunks")
    if arm == "solo":
        return groups[:1]
    return groups if arm.startswith("fed-") else [np.concatenate(groups)]
