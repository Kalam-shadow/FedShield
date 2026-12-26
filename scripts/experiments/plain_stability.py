"""Run the predeclared plain-only GPU comparison without test evaluation."""

import argparse
import json
from pathlib import Path

from fedshield.entrypoints.revision import git_commit
from fedshield.experiments.comparison import run_comparison
from fedshield.experiments.results import compare_stability
from fedshield.experiments.metrics import write_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified complete trials")
    parser.add_argument("--require-cuda", action="store_true", required=True)
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--horizon", dest="study", action="store_const", const="horizon")
    studies.add_argument("--size", dest="study", action="store_const", const="size")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    study = args.study or "stability"
    output = root / "experiments/raw" / study
    run_comparison(
        root / "configs" / f"plain-{study}.yaml", output, git_commit(),
        resume=args.resume, require_cuda=args.require_cuda, plain_stability=True,
    )
    report = compare_stability(output)
    write_metrics(output / f"{study}.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
