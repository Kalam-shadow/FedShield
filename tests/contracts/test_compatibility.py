"""Legacy callers must reach the same implementations and study paths."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from fedshield import comparison, model, privacy, simulation
from fedshield.entrypoints import baseline
from fedshield.experiments import comparison as studies
from fedshield.extensions.models import mobilenet
from fedshield.extensions.privacy import opacus
from scripts import baseline_run, client, coordinator, dp_comparison, dp_report, plain_stability
from scripts.experiments import dp_comparison as dp, plain_stability as stability


def test_original_api_exports():
    assert baseline_run.main is baseline.main
    assert simulation.run_simulation is baseline.run_simulation
    assert comparison.run_comparison is studies.run_comparison
    assert model.create_mobilenetv2 is mobilenet.create_mobilenetv2
    assert privacy.FixedNoiseTrainer is opacus.FixedNoiseTrainer


@pytest.mark.parametrize("command", [baseline_run, client, coordinator, dp_comparison,
                                     dp_report, plain_stability])
def test_original_help_commands(command, monkeypatch):
    monkeypatch.setattr("sys.argv", [command.__name__, "--help"])
    with pytest.raises(SystemExit) as stop:
        command.main()
    assert stop.value.code == 0


@pytest.mark.parametrize("module,option,plan,folder", [
    (dp, "--g4-fixed", "g4-fixed.yaml", "comparison"),
    (stability, "--size", "plain-size.yaml", "size"),
    (stability, "--horizon", "plain-horizon.yaml", "horizon"),
])
def test_moved_scripts_keep_original_paths_and_cuda(module, option, plan, folder, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    runner = Mock(side_effect=InterruptedError)
    monkeypatch.setattr(module, "run_comparison", runner)
    monkeypatch.setenv("FEDSHIELD_GIT_COMMIT", "test")
    monkeypatch.setattr("sys.argv", ["script", option, "--require-cuda"])
    with pytest.raises(InterruptedError):
        module.main()
    assert runner.call_args.args == (root / "configs" / plan, root / "experiments/raw" / folder, "test")
    assert runner.call_args.kwargs["require_cuda"] is True
    if module is dp:
        assert runner.call_args.kwargs["caps"] == studies.G4_CAPS
    else:
        assert runner.call_args.kwargs["plain_stability"] is True
