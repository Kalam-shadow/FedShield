from dataclasses import replace
from pathlib import Path

import pytest
from opacus.accountants.analysis import rdp
from opacus.accountants import RDPAccountant

from fedshield.config import load_plan
from fedshield.experiments.comparison import COHORT_CAPS, verify_fixed_budgets
from fedshield.experiments.results import expected_epsilon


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
