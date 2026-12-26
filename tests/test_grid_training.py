import json

import numpy as np
import pytest

from fedshield.entrypoints.grid_training import compare, load_snapshot


def test_snapshot_owner_and_schema(tmp_path):
    path = tmp_path / "snapshot.npz"
    images = np.zeros((128, 3072), dtype=np.uint8)
    labels = np.zeros(128, dtype=np.int64)
    np.savez(path, images=images, labels=labels, owner="client-0")
    assert len(load_snapshot(path, "client-0")) == 128
    with pytest.raises(ValueError, match="snapshot"):
        load_snapshot(path, "client-1")
    np.savez(path, images=images, labels=labels + 10, owner="client-0")
    with pytest.raises(ValueError, match="snapshot"):
        load_snapshot(path, "client-0")


@pytest.mark.parametrize("field", ["aggregate_sha256", "clients", "round"])
def test_parity_requires_every_round(tmp_path, field):
    (tmp_path / "server").mkdir()
    (tmp_path / "reference").mkdir()
    records = []
    for number in (1, 2):
        records.append({"round": number, "aggregate_sha256": str(number), "clients": [["a", 1, 0.5]]})
        (tmp_path / f"reference/round-{number}-metrics.json").write_text('{"validation": {}}')
    report = {"rounds": records, "seconds": 1.0}
    (tmp_path / "local.json").write_text(json.dumps(report))
    path = tmp_path / "server/grid.json"
    path.write_text(json.dumps(report))
    compare(tmp_path)
    records[0][field] = None
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="differ"):
        compare(tmp_path)
