"""Run the predeclared plain and fixed-noise comparison in a fresh directory."""

from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fedshield.entrypoints.revision import git_commit
from fedshield.config import ExperimentConfig, load_config
from fedshield.entrypoints.simulation import run_simulation
from fedshield.experiments.metrics import write_metrics


def chart(rows, delta):
    """Render the final validation results from the same rows as comparison.json."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="310" viewBox="0 0 880 310">',
        '<rect width="880" height="310" fill="#f7f9fc"/>',
        '<g font-family="sans-serif" fill="#162f49" font-size="15">',
        '<text x="24" y="36" font-size="21" font-weight="bold">FedShield | Fixed-noise pilot</text>',
        f'<text x="24" y="63">Final validation results. Per-client RDP accounting at delta {delta:g}.</text>',
        '<text x="24" y="101">Training</text><text x="164" y="101">Epsilon</text>',
        '<text x="265" y="101">Accuracy</text><text x="570" y="101">Cross-entropy loss</text>',
    ]
    for i, row in enumerate(rows):
        y = 139 + i * 52
        epsilon = row["epsilon_per_client"]
        label = "Plain" if not epsilon else f'Noise {row["noise_multiplier"]:g}'
        budget = f"{max(epsilon.values()):.4f}" if epsilon else "N/A"
        parts.append(f'<text x="24" y="{y}">{label}</text><text x="164" y="{y}">{budget}</text>')
        for x, key, fmt, color in [(265, "accuracy", ".2%", "#2265a0"), (570, "loss", ".4f", "#14796b")]:
            value = row["validation"][key]
            largest = max(r["validation"][key] for r in rows)
            width = 195 * value / largest if largest else 0
            parts.append(f'<rect x="{x}" y="{y-16}" width="{width}" height="19" fill="{color}"/>')
            parts.append(f'<text x="{x+207}" y="{y}">{value:{fmt}}</text>')
    parts.append('<text x="24" y="288" font-size="13">One run per setting. Bars start at zero. '
                 'Epsilon is the largest client estimate in each run.</text></g></svg>')
    return "\n".join(parts)


def run_trial(config: ExperimentConfig, commit: str, output: Path) -> dict:
    print(output.name, flush=True)
    started = perf_counter()
    result = run_simulation(config, commit, output, progress=True)
    return {
        "name": output.name,
        "run_id": result["run_id"],
        "wall_seconds": perf_counter() - started,
        "noise_multiplier": config.privacy.noise_multiplier if config.privacy else None,
        "epsilon_per_client": {
            client: report["epsilon"] for client, report in result.get("accounting", {}).items()
        },
        "validation": result["validation"],
        "test": result["test"],
    }


def main():
    config = load_config("configs/dp-pilot.yaml")
    if config.privacy is None:
        raise ValueError("The pilot requires fixed-noise settings")
    output = Path("experiments/raw") / f"dp-pilot-{uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Pilot output: {output}", flush=True)
    commit = git_commit()
    rows = []
    for privacy in (None, config.privacy, replace(config.privacy, noise_multiplier=1.5)):
        name = "plain" if privacy is None else f"fixed-{privacy.noise_multiplier:g}"
        trial = ExperimentConfig(**(vars(config) | {"privacy": privacy}))
        rows.append(run_trial(trial, commit, output.joinpath(name)))
    comparison = {"git_commit": commit, "delta": config.privacy.delta, "runs": rows}
    write_metrics(output / "comparison.json", comparison)
    (output / "comparison.svg").write_text(chart(rows, config.privacy.delta), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
