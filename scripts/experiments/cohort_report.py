"""Read-only audit of the matched GPU study against the earlier plain replication."""

import json
from pathlib import Path
from statistics import mean, stdev

from fedshield.config import load_plan
from fedshield.experiments.comparison import COHORT_CAPS, verify_fixed_budgets
from fedshield.experiments.results import compare, read_trial

ROOT = Path(__file__).resolve().parents[2]


def audit(raw: Path):
    study = raw / "comparison"
    plan = load_plan(ROOT / "configs/g4-cohort.yaml")
    if load_plan(study / "plan.yaml") != plan:
        raise ValueError("cohort plan mismatch")
    verify_fixed_budgets(plan, COHORT_CAPS)
    report = compare(study)
    for trial in report["trials"]:
        seed = f'seed-{trial["seed"]}'
        name = f'{seed}/{trial["mode"]}'
        result = json.loads((study / name / "result.json").read_text(encoding="utf-8"))
        peak = result.get("peak_allocated_bytes")
        if trial["device"] != "cuda" or type(peak) is not int or peak <= 0:
            raise ValueError(f"{name} requires a CUDA peak measurement")
        trial["peak_mib"] = peak / 2**20
        if trial["mode"] == "plain":
            prior = read_trial(raw / "replication" / seed / "2048", plan[name])
            if (prior["device"] != "cuda" or not prior["git_commit"].startswith("f9565f4")
                    or prior["rounds"] != trial["rounds"]):
                raise ValueError(f"{name} failed replication replay")
    for row in report["summary"]:
        peaks = [trial["peak_mib"] for trial in report["trials"] if trial["mode"] == row["mode"]]
        row["peak_mib"] = {"mean": mean(peaks), "sd": stdev(peaks), "max": max(peaks)}
    return report


if __name__ == "__main__":
    report = audit(ROOT / "experiments/raw")
    for trial in report["trials"]:
        print(trial["seed"], trial["mode"], trial["rounds"][-1],
              round(trial["wall_seconds"], 2), round(trial["peak_mib"], 2))
    for row in report["summary"]:
        print(json.dumps({k: v for k, v in row.items() if k != "mean_rounds"}))
