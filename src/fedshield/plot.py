"""Portable SVG for a verified fixed-noise comparison. No chart dependency."""

from html import escape
import math

_COLORS = ("#0c5b78", "#b54916", "#087262", "#78448f", "#89540a")
_DASH = ("none", "7 3", "2 3")


def _label(x, y, value, *, size=14, bold=False, anchor="start", color="#172e42"):
    weight = 700 if bold else 400
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')


def _series(x, rows, key, title, decimals):
    curves = [(i, row["mean_rounds"]) for i, row in enumerate(rows)
              if row["mean_rounds"][0][key] is not None]
    scale = 100 if key == "accuracy" else 1
    values = [point[key] * scale for _, curve in curves for point in curve]
    step = 10 ** -decimals
    low = math.floor(min(values) / step) * step
    high = max(low + step, math.ceil(max(values) / step) * step)
    parts = [_label(x, 163, title, size=17, bold=True)]
    left = x + 46
    width = 258
    for tick in range(5):
        y = 374 - tick * 44
        value = low + tick * (high - low) / 4
        parts.append(f'<path d="M{left} {y}h{width}" stroke="#dce5ec"/>')
        parts.append(_label(left - 9, y + 4, f"{value:.{decimals + 1}f}", size=12, anchor="end"))
    count = len(curves[0][1])
    spacing = width / max(1, count - 1)
    for tick in sorted({1, max(1, count // 2), count}):
        parts.append(_label(left + (tick - 1) * spacing, 397, tick, size=12, anchor="middle"))
    parts.append(_label(left + width / 2, 418, "Round", anchor="middle", size=12))
    for i, curve in curves:
        color = _COLORS[i % len(_COLORS)]
        points = []
        for j, point in enumerate(curve):
            y = 374 - 176 * (point[key] * scale - low) / (high - low)
            points.append(f"{left + j * spacing:.1f},{y:.1f}")
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
                     f'stroke-width="2.6" stroke-dasharray="{_DASH[i % len(_DASH)]}"/>')
        end_x, end_y = points[-1].split(",")
        parts.append(f'<circle cx="{end_x}" cy="{end_y}" r="4" fill="{color}"/>')
    return "".join(parts)


def comparison_svg(report: dict) -> str:
    rows = report["summary"]
    height = 627 + 42 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" '
        f'viewBox="0 0 1100 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">FedShield validation and privacy comparison</title>',
        '<desc id="desc">Mean validation accuracy and loss by round, cumulative record-level '
        'epsilon and a table of final results. Plain training has no privacy estimate.</desc>',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        '<g font-family="Segoe UI, sans-serif">',
        _label(38, 44, "FedShield   /   Fixed-noise comparison", size=26, bold=True),
        _label(38, 74, f'{report["seed_count"]} paired seeds  ·  {report["round_count"]} rounds  ·  '
               f'Validation only  ·  δ = {report["delta"]:g}  ·  {report["git_commit"][:10]}'),
    ]
    for i, row in enumerate(rows):
        x = 38 + 176 * (i % 6)
        y = 107 + 20 * (i // 6)
        color = _COLORS[i % len(_COLORS)]
        parts.append(f'<path d="M{x} {y}h32" stroke="{color}" stroke-width="3" '
                     f'stroke-dasharray="{_DASH[i % len(_DASH)]}"/>')
        parts.append(_label(x + 40, y + 5, row["mode"], color=color, bold=True))
    parts.extend([
        _series(38, rows, "accuracy", "Accuracy (%)", 0),
        _series(396, rows, "loss", "Cross-entropy loss", 1),
        _series(754, rows, "epsilon", "Cumulative ε per client", 0),
        _label(38, 468, "Final round", size=19, bold=True),
    ])
    columns = (38, 205, 422, 616, 802, 938)
    headers = ("Setting", "Accuracy ± SD", "Loss ± SD", "Δ vs plain (pp)", "Max ε", "Mean time")
    for x, label in zip(columns, headers, strict=True):
        parts.append(_label(x, 502, label, bold=True))
    for i, row in enumerate(rows):
        y = 539 + 42 * i
        parts.append(f'<path d="M38 {y-24}h1024" stroke="#dce5ec"/>')
        values = (row["mode"], f'{row["accuracy"]["mean"]:.2%} ± {row["accuracy"]["sd"]:.2%}',
                  f'{row["loss"]["mean"]:.3f} ± {row["loss"]["sd"]:.3f}',
                  f'{row["accuracy_change_pp"]["mean"]:+.2f}',
                  "N/A" if row["epsilon"] is None else f'{row["epsilon"]:.4f}',
                  f'{row["wall_seconds"]["mean"]:.1f} s')
        for x, value in zip(columns, values, strict=True):
            parts.append(_label(x, y, value))
    parts.extend([
        _label(38, height - 69, "Lines show seed means. SD is the sample standard deviation across seeds. "
               "Paired changes use percentage points.", size=13),
        _label(38, height - 43, "Each privacy curve shows the largest client estimate within one run. "
               "Runs have separate accountants. Secure RNG mode is off.", size=13),
        "</g></svg>",
    ])
    return "\n".join(parts)
