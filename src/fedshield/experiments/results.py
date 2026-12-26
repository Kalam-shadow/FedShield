"""Validate a complete matched experiment before comparing its outcomes."""

from dataclasses import asdict
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean, stdev

import opacus
from opacus.accountants import RDPAccountant

from fedshield.config import ExperimentConfig, FixedNoise, load_plan


@lru_cache(maxsize=512)
def expected_epsilon(privacy: FixedNoise, rate: float, steps: int) -> float:
    """Replay the declared schedule with a fresh accountant, outside training."""
    accountant = RDPAccountant()
    for _ in range(steps):
        accountant.step(noise_multiplier=privacy.noise_multiplier, sample_rate=rate)
    return accountant.get_epsilon(delta=privacy.delta)


def _require_fields(record: dict, expected: dict) -> None:
    for field, value in expected.items():
        if field not in record or record[field] != value:
            raise ValueError(f"missing or mismatched {field}")


def _check_client(client: dict, config: ExperimentConfig, number: int) -> None:
    if config.privacy is None:
        if "privacy" in client:
            raise ValueError("plain run has privacy accounting")
        return

    if "loss" in client:
        raise ValueError("private client exposed training loss")
    privacy = config.privacy
    batches = math.ceil(client["examples"] / config.batch_size)
    steps = config.epochs * batches
    report = client["privacy"]
    _require_fields(report, {
        **asdict(privacy), "accountant": "rdp", "sampling": "poisson",
        "sample_rate": 1 / batches, "round_steps": steps, "steps": steps * number,
        "clipping": "flat_l2", "adjacency": "add/remove",
        "unit": "one training record within this client",
        "secure_mode": False, "opacus_version": opacus.__version__,
    })
    expected = expected_epsilon(privacy, 1 / batches, steps * number)
    if not math.isclose(report["epsilon"], expected, rel_tol=1e-9):
        raise ValueError("epsilon does not match the declared schedule")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_round(record: dict, config: ExperimentConfig, number: int) -> dict:
    score = record["validation"]
    if not 0 <= score["accuracy"] <= 1 or not 0 <= score["loss"] < math.inf:
        raise ValueError("invalid validation metrics")
    _require_fields(score, {"examples": 5000})
    clients = record["client_metrics"]
    if len(clients) != config.client_count:
        raise ValueError("wrong client count")
    size, remainder = divmod(45_000, config.client_count)
    for index, client in enumerate(clients):
        population = config.samples_per_client or size + int(index < remainder)
        _require_fields(client, {"client_id": f"client-{index}", "examples": population})
        _check_client(client, config, number)
    return {
        "round": number, "accuracy": score["accuracy"], "loss": score["loss"],
        "epsilon": max((c["privacy"]["epsilon"] for c in clients if "privacy" in c), default=None),
    }


def read_trial(directory: Path, config: ExperimentConfig) -> dict:
    result = _read(directory / "result.json")
    _require_fields(result, asdict(config))
    if not config.privacy and "accounting" in result:
        raise ValueError("unexpected accountant in plain result")
    duration = result["wall_seconds"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("expected positive runtime")
    identity = {field: result[field] for field in ("run_id", "git_commit", "device")}
    curve = []
    for number in range(1, config.rounds + 1):
        record = _read(directory / f"round-{number}-metrics.json")
        _require_fields(record, {**identity, **asdict(config), "round": number})
        if "test" in record or "test" in result:
            raise ValueError("expected validation-only trials")
        curve.append(_check_round(record, config, number))
    _require_fields(result, {"validation": record["validation"]})
    if config.privacy:
        final = {c["client_id"]: c["privacy"] for c in record["client_metrics"]}
        _require_fields(result, {"accounting": final})
    return {
        **identity, "seed": config.seed, "mode": directory.name, "wall_seconds": duration,
        "noise_multiplier": config.privacy.noise_multiplier if config.privacy else None,
        "rounds": curve,
    }


def _stats(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values), "sd": stdev(values)}


def _summarize(trials: list[dict], controls: dict[int, dict]) -> dict:
    last = [t["rounds"][-1] for t in trials]
    reference = [controls[t["seed"]]["rounds"][-1] for t in trials]
    paired = list(zip(last, reference, strict=True))
    return {
        "mode": trials[0]["mode"],
        "noise_multiplier": trials[0]["noise_multiplier"],
        "epsilon": last[0]["epsilon"],
        "accuracy": _stats([r["accuracy"] for r in last]),
        "loss": _stats([r["loss"] for r in last]),
        "wall_seconds": _stats([t["wall_seconds"] for t in trials]),
        "accuracy_change_pp": _stats([100 * (r["accuracy"] - c["accuracy"]) for r, c in paired]),
        "loss_change": _stats([r["loss"] - c["loss"] for r, c in paired]),
        "mean_rounds": [
            {"round": group[0]["round"], "accuracy": mean(r["accuracy"] for r in group),
             "loss": mean(r["loss"] for r in group), "epsilon": group[0]["epsilon"]}
            for group in zip(*(t["rounds"] for t in trials), strict=True)
        ],
    }


def _verified_trials(root: Path, plan: dict[str, ExperimentConfig]) -> list[dict]:
    """Require all planned pairs, even if interrupted runs left some metrics behind."""
    trials = []
    environment = _read(root / "environment.json")
    identity = {"git_commit": environment.get("git_commit"), "device": environment.get("device")}
    for name, config in plan.items():
        try:
            trial = read_trial(root / name, config)
            _require_fields(trial, identity)
            trials.append(trial)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{name}: {error}") from error
    if len({t["run_id"] for t in trials}) != len(trials):
        raise ValueError("duplicate run ID")
    return trials


def compare_stability(root: Path) -> dict:
    """Compare final scores to the first rate and track within-run loss drift."""
    trials = _verified_trials(root, load_plan(root / "plan.yaml", plain_stability=True))
    reference = trials[0]["mode"]
    controls = {t["seed"]: t for t in trials if t["mode"] == reference}
    summary = []
    for mode in dict.fromkeys(t["mode"] for t in trials):
        group = [t for t in trials if t["mode"] == mode]
        row = _summarize(group, controls)
        row["loss_drift"] = _stats([t["rounds"][-1]["loss"] - t["rounds"][0]["loss"] for t in group])
        summary.append(row)
    return {"reference": reference, "trials": trials, "summary": summary}


def compare(root: Path) -> dict:
    plan = load_plan(root / "plan.yaml")
    trials = _verified_trials(root, plan)
    controls = {t["seed"]: t for t in trials if t["mode"] == "plain"}
    modes = dict.fromkeys(t["mode"] for t in trials)
    return {
        "git_commit": trials[0]["git_commit"],
        "seed_count": len(controls),
        "round_count": len(trials[0]["rounds"]),
        "delta": next(c.privacy.delta for c in plan.values() if c.privacy),
        "trials": trials,
        "summary": [_summarize([t for t in trials if t["mode"] == mode], controls) for mode in modes],
    }
