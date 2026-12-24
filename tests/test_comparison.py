from dataclasses import asdict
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

from fedshield import simulation
from fedshield.comparison import run_comparison
from fedshield.config import load_plan
from fedshield.plot import comparison_svg
from fedshield.results import compare


PLAN = Path("configs/dp-comparison.yaml")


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
        patch.setattr(simulation, "load_cifar10", lambda root: (train, validation, None))
        patch.setattr(simulation, "create_mobilenetv2",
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
    monkeypatch.setattr("fedshield.comparison.run_simulation", simulate)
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
