"""Run the predeclared plain-only GPU comparison without test evaluation."""

import argparse
import json
from pathlib import Path

from baseline_run import git_commit
from fedshield.comparison import run_comparison
from fedshield.results import compare_stability
from fedshield.training import write_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified complete trials")
    parser.add_argument("--require-cuda", action="store_true", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "experiments/raw/stability"
    run_comparison(
        root / "configs/plain-stability.yaml", output, git_commit(),
        resume=args.resume, require_cuda=args.require_cuda, plain_stability=True,
    )
    report = compare_stability(output)
    write_metrics(output / "stability.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
