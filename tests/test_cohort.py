from dataclasses import replace
from pathlib import Path

import pytest
from opacus.accountants.analysis import rdp
from opacus.accountants import RDPAccountant

from fedshield.config import load_plan
from fedshield.experiments.comparison import COHORT_CAPS, verify_fixed_budgets
from fedshield.experiments.results import expected_epsilon
from scripts.experiments import cohort_report


def test_cohort_calibration():
    trials = load_plan(Path("configs/g4-cohort.yaml"))
    assert len(trials) == 12
    assert set(COHORT_CAPS.values()) == {2, 4, 8}
    verify_fixed_budgets(trials, COHORT_CAPS)
    for seed in (45, 46, 47):
        plain = trials[f"seed-{seed}/plain"]
        assert plain.privacy is None and plain.client_count == 2
        assert (plain.samples_per_client, plain.batch_size, plain.epochs) == (2048, 64, 1)
        assert (plain.rounds, plain.learning_rate) == (10, 0.003)
        for sigma, cap in COHORT_CAPS.items():
            trial = trials[f"seed-{seed}/noise-{sigma}"]
            assert replace(trial, privacy=None) == plain
            privacy = trial.privacy
            assert (privacy.max_grad_norm, privacy.delta) == (1, 1e-5)
            below = replace(privacy, noise_multiplier=round(sigma - 0.001, 3))
            assert expected_epsilon(below, 1 / 32, 320) > cap
            if seed == 45:
                orders = RDPAccountant.DEFAULT_ALPHAS
                curve = rdp.compute_rdp(q=1 / 32, noise_multiplier=sigma, steps=1, orders=orders)
                eps, order = rdp.get_privacy_spent(orders=orders, rdp=320 * curve, delta=1e-5)
                print(sigma, eps, order, expected_epsilon(below, 1 / 32, 320))
                assert eps == pytest.approx(expected_epsilon(privacy, 1 / 32, 320))
                assert eps <= cap


@pytest.mark.parametrize("sigma,order", [(1.485, 9.3), (1.011, 5.0), (0.751, 3.0)])
def test_synthetic_schedule_prefixes(sigma, order):
    """Data-free diagnostic only. Reserve future steps at the same floor and order."""
    def cost(multiplier):
        return rdp.compute_rdp(q=1 / 32, noise_multiplier=multiplier, steps=32, orders=[order])

    floor = cost(sigma)
    high = cost(1.25 * sigma)
    assert 0 < high[0] < floor[0]
    for schedule in ([floor, high] * 5, [high, floor] * 5, [floor] * 10):
        spent = 0
        for number, segment in enumerate(schedule, 1):
            spent = spent + segment
            projected = spent + (10 - number) * floor
            eps, _ = rdp.get_privacy_spent(orders=[order], rdp=projected, delta=1e-5)
            assert eps <= COHORT_CAPS[sigma]


def test_audit_requires_cuda_peak_and_exact_replay(tmp_path, monkeypatch):
    import json

    path = tmp_path / "comparison/seed-45/plain"
    path.mkdir(parents=True)
    plan = Path("configs/g4-cohort.yaml").read_bytes()
    (tmp_path / "comparison/plan.yaml").write_bytes(plan)
    trial = dict(seed=45, mode="plain", device="cuda", rounds=[{"loss": 1.0}])
    monkeypatch.setattr(cohort_report, "compare", lambda _: {"trials": [trial], "summary": []})
    monkeypatch.setattr(cohort_report, "read_trial", lambda *_: dict(trial, git_commit="f9565f4", rounds=[]))
    result = path / "result.json"
    for value in (None, 0, -1, True):
        result.write_text(json.dumps({"peak_allocated_bytes": value}))
        with pytest.raises(ValueError, match="CUDA peak"):
            cohort_report.audit(tmp_path)
    result.write_text(json.dumps({"peak_allocated_bytes": 2048}))
    with pytest.raises(ValueError, match="replication"):
        cohort_report.audit(tmp_path)
