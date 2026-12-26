"""Run all matched plain and fixed-noise trials in a fresh local directory."""

import argparse
from pathlib import Path

from fedshield.entrypoints.revision import git_commit
from fedshield.experiments.comparison import COHORT_CAPS, G4_CAPS, run_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse verified whole trials only")
    parser.add_argument("--require-cuda", action="store_true", help="Stop before training if CUDA is unavailable")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--g4-fixed", action="store_true", help="Use the original RTX 3050 controls")
    study.add_argument("--g4-cohort", action="store_true", help="Use the 2,048-example controls")
    args = parser.parse_args()
    if (args.g4_fixed or args.g4_cohort) and not args.require_cuda:
        parser.error("G4 requires --require-cuda")
    root = Path(__file__).resolve().parents[2]
    plan, caps = "dp-comparison.yaml", None
    if args.g4_fixed:
        plan, caps = "g4-fixed.yaml", G4_CAPS
    elif args.g4_cohort:
        plan, caps = "g4-cohort.yaml", COHORT_CAPS
    run_comparison(
        root / "configs" / plan, root / "experiments/raw/comparison",
        git_commit(), resume=args.resume, require_cuda=args.require_cuda,
        caps=caps,
    )


if __name__ == "__main__":
    main()
