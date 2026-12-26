"""One-host, plain MobileNetV2 parity study with separate client snapshots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from fedshield.config import ExperimentConfig
from fedshield.core import RoundRequest, run_round
from fedshield.entrypoints.fixture import CLIENTS
from fedshield.entrypoints.simulation import Strategies, run_simulation
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.datasets.cifar10 import CIFAR10, CifarDataset
from fedshield.extensions.datasets.partition import partition_indices
from fedshield.extensions.models.mobilenet import MOBILENET
from fedshield.extensions.models.pytorch import model_parameters
from fedshield.extensions.training.client import NumPyFederatedClient

PLAN = ExperimentConfig(seed=42, client_count=2, rounds=2, dataset="CIFAR-10",
                        model="MobileNetV2", partition="iid", epochs=1, batch_size=64,
                        learning_rate=0.003, samples_per_client=128)
ROOT = Path("/study")


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("the parity study requires CUDA")
    torch.use_deterministic_algorithms(True)


def load_snapshot(path: Path, name: str) -> CifarDataset:
    with np.load(path, allow_pickle=False) as shard:
        images, labels = shard["images"], shard["labels"]
        if (shard["owner"].item() != name or images.shape != (PLAN.samples_per_client, 3072)
                or images.dtype != np.uint8 or labels.shape != (PLAN.samples_per_client,)
                or labels.dtype != np.int64 or not np.all((labels >= 0) & (labels < 10))):
            raise ValueError("wrong snapshot owner, schema or count")
        return CifarDataset(images, labels)


def participant(name: str) -> NumPyFederatedClient:
    require_cuda()
    dataset = load_snapshot(Path("/snapshot.npz"), name)
    return NumPyFederatedClient(
        name, MOBILENET.create().cuda(), dataset, np.arange(len(dataset)), torch.device("cuda"),
        PLAN.seed + CLIENTS.index(name), PLAN.epochs, PLAN.batch_size, PLAN.learning_rate,
    )


class Evidence(FlowerFedAvg):
    """Capture aggregate identity and ordered metrics before validation."""

    def __init__(self):
        super().__init__()
        self.rounds = []

    def aggregate(self, round_number, updates):
        parameters = super().aggregate(round_number, updates)
        digest = sha256()
        for array in parameters:
            digest.update(array.tobytes())
        self.rounds.append({
            "round": round_number, "aggregate_sha256": digest.hexdigest(),
            "clients": [[u.client_id, u.examples, u.loss] for u in updates],
        })
        return parameters

    def save(self, path: Path, start: float):
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"rounds": self.rounds, "seconds": monotonic() - start}, stream, allow_nan=False)


def prepare(commit: str):
    """Trusted, offline provisioning. This process can see the original dataset."""
    require_cuda()
    (ROOT / "server").mkdir()
    data = CIFAR10.load(False)
    parts = partition_indices(np.arange(data.training_size), PLAN.client_count, PLAN.seed)
    for name, indices in zip(CLIENTS, parts, strict=True):
        shard = data.make_subset(indices[:PLAN.samples_per_client])
        with (ROOT / f"{name}.npz").open("xb") as out:
            np.savez(out, images=shard.data, labels=shard.labels, owner=name)
    del data
    evidence = Evidence()
    started = monotonic()
    run_simulation(PLAN, commit, ROOT / "reference", evaluate_test=False, progress=True,
                   strategies=Strategies(aggregator=lambda: evidence))
    evidence.save(ROOT / "local.json", started)


def distributed(runtime):
    """SuperLink has no training or evaluation data. Aggregation stays on CPU."""
    started = monotonic()
    torch.manual_seed(PLAN.seed)
    parameters = model_parameters(MOBILENET.create())
    evidence = Evidence()
    for number in range(1, PLAN.rounds + 1):
        result = run_round(RoundRequest(number, parameters), runtime, evidence)
        parameters = result.parameters
        print(f"Grid model round {number} complete", flush=True)
    evidence.save(ROOT / "grid.json", started)


def compare(root: Path):
    local = json.loads((root / "local.json").read_text())
    managed = json.loads((root / "server/grid.json").read_text())
    if len(local["rounds"]) != PLAN.rounds or managed["rounds"] != local["rounds"]:
        raise ValueError("Grid and simulation differ in aggregate weights or client metrics")
    for number in range(1, PLAN.rounds + 1):
        record = root / "reference" / f"round-{number}-metrics.json"
        print(f"Round {number} matched. Local validation", json.loads(record.read_text())["validation"])
    print("Seconds including local validation", local["seconds"])
    print("Grid seconds excluding validation and discovery", managed["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", metavar="REVISION")
    group.add_argument("--compare", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare(ROOT)
    elif args.require_cuda:
        prepare(args.prepare)
    else:
        parser.error("preparing a reference requires --require-cuda")
