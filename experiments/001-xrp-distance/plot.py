"""Rebuild recordings.svg with Python's standard library. No robot required."""

import csv
from html import escape
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RUNS = [
    ("usb-20261219-153354.csv", "Initial position", "#61ddca"),
    ("target-20261219-153640.csv", "Farther target", "#ffab6b"),
    ("target-20261219-153818.csv", "New position", "#91bcff"),
]


def distances(filename):
    with (HERE / "raw" / filename).open(encoding="utf-8", newline="") as source:
        values = [float(row["cm"]) for row in csv.DictReader(source)]
    if len(values) != 60 or not all(14 <= v <= 40 for v in values):
        raise ValueError(f"Check the recording length and plot scale for {filename}")
    return values


def render():
    series = [distances(run[0]) for run in RUNS]
    midpoint = (median(series[0][:30]) + median(series[1][:30])) / 2
    medians = ", ".join(f"{median(values):.2f}" for values in series)
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="460" '
            'viewBox="0 0 1000 460" role="img" aria-labelledby="title desc">'
        ),
        '<title id="title">XRP ultrasonic distance across three positions</title>',
        (
            f'<desc id="desc">Each panel shows 60 readings in capture order. Median distances '
            f"were {medians} cm respectively. In each of the first two panels the first 30 "
            "readings trained the model, and the next 30 checked it. The third position was "
            f"used only for a fresh check. The dashed {midpoint:.2f} cm line is a simple "
            "comparison threshold calculated from the training data.</desc>"
        ),
        '<rect width="1000" height="460" rx="16" fill="#101822"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, value, size=16, color="#b9c9d9", anchor="start", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    def y(cm):
        return 163 + (40 - cm) * 7.75

    label(30, 42, "XRP ultrasonic distance", 25, "#f3f7fc", weight=700)
    label(967, 40, "180 readings in capture order", 17, anchor="end")
    svg.append('<path d="M30 61H970" stroke="#334251"/>')
    label(52, 137, "cm", anchor="end")
    for cm in range(15, 41, 5):
        label(52, y(cm) + 5, str(cm), anchor="end")

    for i, ((_, name, color), values) in enumerate(zip(RUNS, series)):
        left = 68 + i * 306
        label(left, 94, f"0{i + 1}  /  {name}", 17)
        label(left, 131, f"{median(values):.2f} cm", 29, color, weight=700)
        label(left + 153, 130, "median")
        svg.append(f'<g transform="translate({left} 0)">')
        svg.append('<rect y="151" width="288" height="218" rx="5" fill="#192634"/>')
        for cm in range(15, 41, 5):
            svg.append(f'<path d="M0 {y(cm)}h288" stroke="#324353"/>')
        svg.append(
            f'<path d="M0 {y(midpoint):.2f}h288" stroke="#b9c9d9" '
            'stroke-dasharray="6 5" stroke-width="1.5"/>'
        )
        if i < 2:
            svg.append(
                '<path d="M144 151V402" stroke="#627487" stroke-dasharray="3 4"/>'
            )
            label(72, 395, "Train · 30", anchor="middle")
            label(216, 395, "Check · 30", anchor="middle")
        else:
            label(144, 395, "Fresh check · 60", anchor="middle")

        # Half-step padding centers the split exactly between readings 30 and 31.
        points = [((j + 0.5) * 288 / 60, y(v)) for j, v in enumerate(values)]
        trace = " ".join(f"{x:.2f},{v:.2f}" for x, v in points)
        svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{trace}"/>'
        )
        for x, v in points:
            svg.append(f'<circle cx="{x:.2f}" cy="{v:.2f}" r="1.9" fill="{color}"/>')
        svg.append("</g>")

    svg.append(
        '<path d="M68 432h41" stroke="#b9c9d9" stroke-dasharray="6 5" stroke-width="1.5"/>'
    )
    label(
        120,
        437,
        f"Simple baseline at {midpoint:.2f} cm, halfway between the two training medians",
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    (HERE / "recordings.svg").write_text(render(), encoding="utf-8")
