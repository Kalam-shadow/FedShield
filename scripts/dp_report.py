"""Audit a complete matched comparison and rebuild its local report."""

import argparse
from pathlib import Path

from fedshield.plot import comparison_svg
from fedshield.results import compare
from fedshield.training import write_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing plan.yaml and trial results")
    root = parser.parse_args().directory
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
