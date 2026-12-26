"""Audit a complete matched comparison and rebuild its local report."""

import argparse
from pathlib import Path

from fedshield.experiments.plot import comparison_svg
from fedshield.experiments.results import compare
from fedshield.experiments.metrics import write_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "experiments/raw/comparison"
    try:
        report = compare(root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    svg = comparison_svg(report)
    write_metrics(root / "comparison.json", report)
    (root / "comparison.svg").write_text(svg, encoding="utf-8")
    for row in report["summary"]:
        print(f'{row["mode"]}: validation {row["accuracy"]["mean"]:.2%}, '
              f'loss {row["loss"]["mean"]:.4f}, '
              f'paired change {row["accuracy_change_pp"]["mean"]:+.2f} pp, '
              f'epsilon {row["epsilon"]}, mean runtime {row["wall_seconds"]["mean"]:.1f} s')


if __name__ == "__main__":
    main()
