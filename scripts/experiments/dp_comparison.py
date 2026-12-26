"""Run all matched plain and fixed-noise trials in a fresh local directory."""

import argparse
from pathlib import Path

from fedshield.entrypoints.revision import git_commit
from fedshield.experiments.comparison import G4_CAPS, run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified whole trials only")
    parser.add_argument("--require-cuda", action="store_true", help="Stop before training if CUDA is unavailable")
    parser.add_argument("--g4-fixed", action="store_true", help="Use the budgeted RTX 3050 controls")
    args = parser.parse_args()
    if args.g4_fixed and not args.require_cuda:
        parser.error("--g4-fixed requires --require-cuda")
    root = Path(__file__).resolve().parents[2]
    plan = "g4-fixed.yaml" if args.g4_fixed else "dp-comparison.yaml"
    run_comparison(
        root / "configs" / plan, root / "experiments/raw/comparison",
        git_commit(), resume=args.resume, require_cuda=args.require_cuda,
        caps=G4_CAPS if args.g4_fixed else None,
    )


if __name__ == "__main__":
    main()
