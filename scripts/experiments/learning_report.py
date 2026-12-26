"""Read four mounted study folders and check the repeated control before comparison."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

from fedshield.experiments.controls import ARMS

ROOT = Path("experiments/raw")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def curve(path):
    return [read(path / f"round-{i}-metrics.json")["validation"] for i in range(1, 11)]


def controls(seed, arm):
    record = read(ROOT / "controls" / f"{seed}-{arm}.json")
    if (record["seed"], record["arm"]) != (seed, arm):
        raise ValueError("control identity mismatch")
    scores = record["validation"]
    if arm == "fed-repeat" and scores != curve(ROOT / "comparison" / f"seed-{seed}" / "plain"):
        raise ValueError("replay differs from historical control")
    return scores


def summary(rows):
    for scores in rows:
        if len(scores) != 10 or any(
            v["examples"] != 5000 or not 0 <= v["accuracy"] <= 1 or not 0 <= v["loss"] < math.inf
            for v in scores
        ):
            raise ValueError("invalid validation curve")
    return {
        "accuracy_pct": [100 * row[-1]["accuracy"] for row in rows],
        "loss": [row[-1]["loss"] for row in rows],
        "loss_drift": [row[-1]["loss"] - row[0]["loss"] for row in rows],
    }


def report(study, group, reference):
    print(study, "vs", reference)
    for key, values in group[study].items():
        paired = [v - r for v, r in zip(values, group[reference][key], strict=True)]
        print(f"  {key} {values} mean={mean(values):.5f} sd={stdev(values):.5f} "
              f"change={mean(paired):.5f} sd={stdev(paired):.5f}")


def main():
    seeds = (42, 43, 44)
    group = {arm: summary([controls(seed, arm) for seed in seeds]) for arm in ARMS}
    for rate in ("lr-0.003", "lr-0.001"):
        group[rate] = summary([curve(ROOT / "size" / f"seed-{seed}" / rate) for seed in seeds])
    references = {"central": "pooled", "central-fresh": "central"}
    for arm in group:
        report(arm, group, references.get(arm, "fed-repeat"))
    replication = {
        size: summary([curve(ROOT / "replication" / f"seed-{seed}" / size) for seed in (45, 46, 47)])
        for size in ("512", "2048")
    }
    for size in replication:
        report(size, replication, "512")


if __name__ == "__main__":
    main()
