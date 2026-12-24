"""Run all matched plain and fixed-noise trials in a fresh local directory."""

import argparse
from pathlib import Path

from baseline_run import git_commit
from fedshield.comparison import run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified whole trials only")
    parser.add_argument("--require-cuda", action="store_true", help="Stop before training if CUDA is unavailable")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run_comparison(
        root / "configs/dp-comparison.yaml", root / "experiments/raw/comparison",
        git_commit(), resume=args.resume, require_cuda=args.require_cuda,
    )


if __name__ == "__main__":
    main()
