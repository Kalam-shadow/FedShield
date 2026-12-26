"""Exercise command wiring with temporary storage, without starting a study."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock

import pytest

from fedshield.config import load_plan
from scripts import dp_pilot, learning_report, replicate_size
from scripts.experiments import dp_pilot as pilot, learning_report as report, replicate_size as replica


@pytest.fixture
def study_root(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    for name in ("plain-size.yaml", "dp-pilot.yaml"):
        copyfile(Path("configs") / name, tmp_path / "configs" / name)
    (tmp_path / "experiments/raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FEDSHIELD_GIT_COMMIT", "test")
    return tmp_path / "experiments/raw"


def test_replication_preserves_plan_order_and_validation_only(study_root, monkeypatch):
    reference = load_plan(Path("configs/plain-size.yaml"), plain_stability=True)["seed-42/lr-0.003"]
    monkeypatch.setattr("sys.argv", ["replicate_size.py", "--require-cuda"])
    monkeypatch.setattr(replica.torch.cuda, "is_available", lambda: True)
    simulate = Mock(side_effect=lambda *args, **kwargs: {"validation": {}})
    audit = Mock()
    monkeypatch.setattr(replica, "run_simulation", simulate)
    monkeypatch.setattr(replica, "read_trial", audit)
    replicate_size.main()
    pairs = [(45, 512), (45, 2048), (46, 2048), (46, 512), (47, 512), (47, 2048)]
    assert simulate.call_count == audit.call_count == len(pairs)
    for index, (seed, size) in enumerate(pairs):
        expected = replace(reference, seed=seed, samples_per_client=size)
        path = Path("experiments/raw/replication") / f"seed-{seed}" / str(size)
        call = simulate.call_args_list[index]
        assert call.args == (expected, "test", path)
        assert call.kwargs == {"evaluate_test": False}
        assert audit.call_args_list[index].args == (path, expected)
        assert (study_root / "replication" / f"seed-{seed}" / str(size) / "result.json").is_file()
    with pytest.raises(FileExistsError):
        replicate_size.main()


def test_pilot_still_produces_three_rows_and_chart(study_root, monkeypatch):
    result = {"run_id": "test", "validation": {"accuracy": 0.2, "loss": 2.0}, "test": {}}
    simulate = Mock(return_value=result)
    monkeypatch.setattr(pilot, "run_simulation", simulate)
    dp_pilot.main()
    directory, = study_root.glob("dp-pilot-*")
    summary = json.loads((directory / "comparison.json").read_text())
    assert [row["noise_multiplier"] for row in summary["runs"]] == [None, 1.0, 1.5]
    assert summary["git_commit"] == "test"
    assert (directory / "comparison.svg").read_text().startswith("<svg")


def test_learning_report_rejects_mismatched_replay(study_root, monkeypatch):
    (study_root / "controls").mkdir()
    path = study_root / "controls/42-fed-repeat.json"
    path.write_text(json.dumps({"seed": 42, "arm": "fed-repeat", "validation": []}))
    monkeypatch.setattr(report, "curve", lambda _: [{"accuracy": 0.5}])
    with pytest.raises(ValueError, match="historical control"):
        learning_report.main()
