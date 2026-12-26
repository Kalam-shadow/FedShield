from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
from unittest.mock import Mock
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
import yaml

from fedshield.entrypoints import simulation
from fedshield.comparison import G4_CAPS, run_comparison, verify_fixed_budgets
from fedshield.config import load_plan
from fedshield.plot import comparison_svg
from fedshield.results import compare, compare_stability, expected_epsilon


PLAN = Path("configs/dp-comparison.yaml")
STABILITY = Path("configs/plain-stability.yaml")
FIXED = Path("configs/g4-fixed.yaml")


def test_horizon_repeats_lower_rates_for_thirty_rounds():
    original = load_plan(STABILITY, plain_stability=True)
    followup = load_plan(Path("configs/plain-horizon.yaml"), plain_stability=True)
    assert followup == {k: replace(v, rounds=30) for k, v in original.items() if v.learning_rate < 0.01}


def test_g4_fixed_caps_and_adjacent_grid_points():
    trials = load_plan(FIXED)
    assert len(trials) == 12
    assert set(G4_CAPS.values()) == {2, 4, 8}
    verify_fixed_budgets(trials, G4_CAPS)
    for config in trials.values():
        if config.privacy:
            assert config.privacy.delta == pytest.approx(1e-5)
            sigma = config.privacy.noise_multiplier
            below = replace(config.privacy, noise_multiplier=round(sigma - 0.001, 3))
            assert expected_epsilon(below, 0.125, 80) > G4_CAPS[sigma]


def test_stricter_delta_still_requires_recalibration():
    trial = load_plan(FIXED)["seed-42/noise-2.679"]
    stricter = replace(trial, privacy=replace(trial.privacy, delta=1e-6))
    with pytest.raises(ValueError, match="epsilon cap"):
        verify_fixed_budgets({"strict": stricter}, {2.679: 2})


@pytest.mark.parametrize("change", ["rounds", "delta", "multiplier"])
def test_rejects_unverified_g4_plan_before_output(tmp_path, change):
    data = yaml.safe_load(FIXED.read_text())
    if change == "rounds":
        data["experiment"]["rounds"] += 1
    elif change == "delta":
        data["delta"] *= 2
    else:
        data["noise_multipliers"].pop()
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(data))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="epsilon cap|delta|budget"):
        run_comparison(plan, output, "test", caps=G4_CAPS)
    assert not output.exists()


def test_stability_changes_only_plain_learning_rate():
    reference = load_plan(PLAN)
    trials = load_plan(STABILITY, plain_stability=True)
    assert len(trials) == 9
    for seed in (42, 43, 44):
        plain = reference[f"seed-{seed}/plain"]
        for rate in (0.01, 0.003, 0.001):
            trial = trials[f"seed-{seed}/lr-{rate}"]
            assert asdict(trial) == {**asdict(plain), "learning_rate": rate}
    with pytest.raises(ValueError, match="plan fields"):
        load_plan(PLAN, plain_stability=True)
    with pytest.raises(ValueError, match="plan fields"):
        load_plan(STABILITY)


def test_stability_report_pairs_rotated_trials(tmp_path, monkeypatch):
    def simulate(config, commit, output, *, evaluate_test, progress):
        assert not evaluate_test
        assert config.privacy is None
        output.mkdir(parents=True)
        result = dict(asdict(config), device="cpu", git_commit=commit, run_id=output.name)
        clients = [{"client_id": f"client-{i}", "examples": 512} for i in range(2)]
        for number in range(1, 11):
            result["validation"] = dict(accuracy=config.seed / 100 + config.learning_rate,
                                        loss=2 + number * config.learning_rate, examples=5000)
            record = dict(result, round=number, client_metrics=clients)
            (output / f"round-{number}-metrics.json").write_text(json.dumps(record))
        return result

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("fedshield.experiments.comparison.run_simulation", simulate)
    output = tmp_path / "study"
    run_comparison(STABILITY, output, "example", plain_stability=True)
    report = compare_stability(output)
    assert report["reference"] == "lr-0.01"
    candidate = report["summary"][1]
    assert candidate["accuracy_change_pp"]["mean"] == pytest.approx(-0.7)
    assert candidate["accuracy_change_pp"]["sd"] == pytest.approx(0)
    assert candidate["loss_change"]["mean"] == pytest.approx(-0.07)
    assert candidate["loss_drift"]["mean"] == pytest.approx(0.027)


def test_requested_gpu_cannot_silently_fall_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "study"
    with pytest.raises(RuntimeError, match="CUDA required"):
        run_comparison(PLAN, output, "test", require_cuda=True)
    assert not output.exists()


def test_predeclared_plan_has_matching_trials_and_rotates_order():
    trials = load_plan(PLAN)
    assert len(trials) == 9
    expected = {42: "plain", 43: "noise-1.0", 44: "noise-1.5"}
    for seed, first_mode in expected.items():
        names = [key for key, trial in trials.items() if trial.seed == seed]
        assert names[0] == f"seed-{seed}/{first_mode}"
        plain = asdict(trials[f"seed-{seed}/plain"])
        assert plain["privacy"] is None
        for level in (1.0, 1.5):
            trial = asdict(trials[f"seed-{seed}/noise-{level}"])
            assert trial["privacy"]["noise_multiplier"] == level
            assert trial | {"privacy": None} == plain


@pytest.mark.parametrize("field,value", [
    ("seeds", [1]), ("seeds", [42, 42]), ("noise_multipliers", [1, 1.0]),
    ("noise_multipliers", []), ("noise_multipliers", [-1]), ("extra", True),
])
def test_invalid_plan_fails_before_creating_output(tmp_path, field, value):
    data = yaml.safe_load(PLAN.read_text())
    data[field] = value
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(data))
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        run_comparison(plan, output, "test")
    assert not output.exists()


@pytest.fixture(scope="module")
def complete_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("matched")
    plan = yaml.safe_load(PLAN.read_text())
    plan.update(seeds=[42, 43], noise_multipliers=[1.0])
    plan["experiment"].update(rounds=2, samples_per_client=8, batch_size=4)
    path = folder / "settings.yaml"
    path.write_text(yaml.safe_dump(plan))
    train = (np.zeros((16, 3072), dtype=np.uint8), np.arange(16) % 10)
    validation = (np.zeros((1, 3072), dtype=np.uint8), np.zeros(1, dtype=np.int64))
    scores = iter([0.1, 0.2, 0.1, 0.18, 0.1, 0.24, 0.1, 0.3])

    def fake_evaluate(model, dataset, batch_size, device):
        assert len(dataset) == 1
        return {"accuracy": next(scores), "loss": 2.4, "examples": 5000}

    output = folder / "output"
    with pytest.MonkeyPatch.context() as patch:
        # A non-dataset test sentinel makes accidental test evaluation fail.
        patch.setattr("fedshield.extensions.datasets.cifar10.load_cifar10", lambda root: (train, validation, None))
        patch.setattr("fedshield.extensions.models.mobilenet.create_mobilenetv2",
                      lambda: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)))
        patch.setattr(simulation, "evaluate", fake_evaluate)
        run_comparison(path, output, "test")
    return output


def test_matched_report_pairs_by_seed_and_skips_test(complete_run):
    report = compare(complete_run)
    plain, dp = report["summary"]
    assert plain["accuracy"]["mean"] == pytest.approx(0.25)
    assert plain["epsilon"] is None
    assert dp["accuracy_change_pp"]["mean"] == pytest.approx(-4)
    assert dp["accuracy_change_pp"]["sd"] == pytest.approx(math.sqrt(8))
    assert dp["mean_rounds"][0]["epsilon"] < dp["epsilon"]
    assert len(report["trials"]) == 4
    svg = ElementTree.fromstring(comparison_svg(report))
    assert len(svg.findall(".//{*}polyline")) == 5
    checkpoint = complete_run / "seed-42/plain/mobilenetv2-fedavg-final.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["metrics"] == {"validation_accuracy": 0.2}


def test_existing_comparison_is_preserved(complete_run):
    plan = complete_run / "plan.yaml"
    with pytest.raises(FileExistsError):
        run_comparison(plan, complete_run, "test")


def test_resume_verifies_each_trial_and_restarts_partial(complete_run, tmp_path, monkeypatch):
    output = tmp_path / "study"
    shutil.copytree(complete_run, output)
    plan = output / "plan.yaml"
    final = output / "seed-43/plain"
    partial = final.with_name("plain.partial-old")
    final.rename(partial)
    simulate = Mock(side_effect=InterruptedError)
    monkeypatch.setattr("fedshield.experiments.comparison.run_simulation", simulate)
    with pytest.raises(InterruptedError):
        run_comparison(plan, output, "test", resume=True)
    simulate.assert_called_once()
    config, _, new_attempt = simulate.call_args.args
    assert config.seed == 43
    assert config.privacy is None
    assert new_attempt != partial
    assert (partial / "round-1-metrics.json").exists()


def test_resume_rejects_changed_revision_or_plan(complete_run, tmp_path):
    plan = complete_run / "plan.yaml"
    changed = tmp_path / "changed.yaml"
    changed.write_text(plan.read_text().replace("rounds: 2", "rounds: 3"))
    with pytest.raises(ValueError, match="revision"):
        run_comparison(plan, complete_run, "other", resume=True)
    with pytest.raises(ValueError, match="plan changed"):
        run_comparison(changed, complete_run, "test", resume=True)


@pytest.mark.parametrize("field,value", [
    ("seed", 999), ("git_commit", "different"), ("test", {}), ("epsilon", 0.2),
    ("steps", 99), ("sample_rate", 0.1), ("examples", 7), ("loss", 3.0),
    ("secure_mode", True), ("opacus_version", "unknown"), ("unit", "whole client"),
])
def test_report_rejects_inconsistent_evidence(complete_run, tmp_path, field, value):
    output = tmp_path / "copy"
    shutil.copytree(complete_run, output, ignore=shutil.ignore_patterns("*.pt"))
    path = output / "seed-42/noise-1.0/round-1-metrics.json"
    record = json.loads(path.read_text())
    client = record["client_metrics"][0]
    if field in {"steps", "sample_rate", "epsilon", "secure_mode", "opacus_version", "unit"}:
        client["privacy"][field] = value
    elif field in {"examples", "loss"}:
        client[field] = value
    else:
        record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="seed-42/noise-1.0"):
        compare(output)


def test_report_checks_environment(complete_run, tmp_path):
    output = tmp_path / "copy"
    shutil.copytree(complete_run, output, ignore=shutil.ignore_patterns("*.pt"))
    path = output / "environment.json"
    environment = json.loads(path.read_text())
    environment["git_commit"] = "different"
    path.write_text(json.dumps(environment))
    with pytest.raises(ValueError, match="git_commit"):
        compare(output)
