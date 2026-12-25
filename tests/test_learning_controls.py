from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fedshield.config import load_plan
from fedshield.results import expected_epsilon
from scripts.learning_controls import chunks


def test_size_plan_and_data_free_calibration():
    plan = load_plan(Path("configs/plain-size.yaml"), plain_stability=True)
    fixed = load_plan(Path("configs/g4-fixed.yaml"))
    assert len(plan) == 6
    for seed in (42, 43, 44):
        for rate in (0.003, 0.001):
            assert plan[f"seed-{seed}/lr-{rate}"] == replace(
                fixed[f"seed-{seed}/plain"], samples_per_client=2048, learning_rate=rate)
    privacy = fixed["seed-42/noise-2.679"].privacy
    for cap, sigma in ((2, 1.485), (4, 1.011), (8, 0.751)):
        below = replace(privacy, noise_multiplier=round(sigma - 0.001, 3))
        assert expected_epsilon(replace(privacy, noise_multiplier=sigma), 1/32, 320) <= cap
        assert expected_epsilon(below, 1/32, 320) > cap


def test_matched_training_sets():
    parts = np.arange(10240).reshape(2, -1)
    seen = []
    for block in range(1, 11):
        fed = chunks(parts, "fed-repeat", block)
        np.testing.assert_array_equal(fed[0], chunks(parts, "solo", block)[0])
        for arm in ("pooled", "central"):
            np.testing.assert_array_equal(np.concatenate(fed), chunks(parts, arm, block)[0])
        fresh = np.concatenate(chunks(parts, "fed-fresh", block))
        np.testing.assert_array_equal(fresh, chunks(parts, "central-fresh", block)[0])
        seen.extend(fresh)
    assert len(set(seen)) == len(seen) == 10240
    with pytest.raises(ValueError):
        chunks(parts, "fed-fresh", 11)
