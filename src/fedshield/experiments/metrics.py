"""Write local experiment outputs."""

import json
from pathlib import Path


def write_metrics(path: str | Path, metrics: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
