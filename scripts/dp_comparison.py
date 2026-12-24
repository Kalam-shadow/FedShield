"""Run all matched plain and fixed-noise trials in a fresh local directory."""

import argparse
from pathlib import Path

from baseline_run import git_commit
from fedshield.comparison import run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("configs/dp-comparison.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/raw/comparison"))
    parser.add_argument("--resume", action="store_true", help="Reuse verified whole trials only")
    parser.add_argument("--require-cuda", action="store_true", help="Stop before training if CUDA is unavailable")
    args = parser.parse_args()
    run_comparison(args.plan, args.output_dir, git_commit(), resume=args.resume, require_cuda=args.require_cuda)


if __name__ == "__main__":
    main()
