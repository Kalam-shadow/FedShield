import numpy as np
import pytest

from scripts.learning_controls import chunks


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
