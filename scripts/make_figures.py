#!/usr/bin/env python3
"""The main figure and the results tables, from results/summary.json.

    PYTHONPATH=. python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
CONDITIONS = {
    "same": "as in training",
    "blur": "strong blur",
    "dark": "darkness",
    "occlusion": "occlusion",
    "focal": "wrong focal length",
    "mix": "changing mix",
}
# name in the results, label, colour, filled marker
PLOTTED = (
    ("fixed", "fixed noise", ORANGE, True),
    ("analytic", "analytic model", AQUA, True),
    ("learned", "learned", BLUE, True),
    ("learned_gate", "learned with gate", BLUE, False),
)
TABLE = {
    "odometry": "Odometry only",
    "fixed": "Fixed",
    "fixed_gate": "Fixed with gate",
    "fixed_likelihood": "Fixed, likelihood fit",
    "analytic": "Analytic",
    "learned": "Learned",
    "learned_gate": "Learned with gate",
    "condition_statistics": "Condition statistics",
}


def main_figure(summary, path):
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), sharey=True, dpi=170)
    panels = (
        (axes[0], "position_rmse_m", 100.0, "position error (cm, log scale)"),
        (axes[1], "coverage_95", 100.0, "coverage of the 95 % ellipse (%)"),
    )
    for axis, metric, factor, title in panels:
        for row, condition in enumerate(CONDITIONS):
            for i, (method, label, colour, filled) in enumerate(PLOTTED):
                mean, low, high = (
                    factor * v
                    for v in summary[condition]["methods"][method][metric]
                )
                axis.errorbar(
                    mean,
                    row + 0.18 * (i - 1.5),
                    xerr=[[mean - low], [high - mean]],
                    fmt="o" if filled else "D",
                    color=colour,
                    markerfacecolor=colour if filled else "white",
                    markersize=5.5 if filled else 4.8,
                    linewidth=1.5,
                    label=label if row == 0 else None,
                )
            if row:
                axis.axhline(row - 0.5, color="#e4e4e4", linewidth=0.8)
        axis.set_title(title, fontsize=10, color="#191919")
        axis.grid(axis="x", color="#ececec", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=GREY, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_xscale("log")
    ticks = [1, 2, 3, 5, 10, 20]
    low, high = axes[0].get_xlim()
    shown = [t for t in ticks if low < t < high]
    axes[0].set_xticks(shown, [str(t) for t in shown])
    axes[0].set_xticks([], minor=True)
    axes[0].set_yticks(range(len(CONDITIONS)), list(CONDITIONS.values()))
    axes[0].tick_params(axis="y", labelcolor="#191919")
    axes[0].set_ylim(len(CONDITIONS) - 0.5, -0.5)
    axes[1].axvline(95, color=GREY, linestyle="--", linewidth=1)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(PLOTTED),
        frameon=False,
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def table(summary, metric, show):
    """A markdown table with one line per method and one column per condition."""
    lines = [
        "| Method | " + " | ".join(CONDITIONS.values()) + " |",
        "|---" * (len(CONDITIONS) + 1) + "|",
    ]
    for method, label in TABLE.items():
        cells = [
            show(summary[c]["methods"][method][metric][0]) for c in CONDITIONS
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    data = json.loads((ROOT / "results" / "summary.json").read_text())
    summary = data["conditions"]
    main_figure(summary, ROOT / "docs" / "figures" / "results.png")
    tables = (
        ("Position error (cm)", "position_rmse_m", lambda v: f"{100 * v:.2f}"),
        ("Coverage of the 95 % ellipse (%)", "coverage_95", lambda v: f"{100 * v:.0f}"),
        ("Heading error (mrad)", "heading_rmse_rad", lambda v: f"{1000 * v:.1f}"),
        ("Worst error of a run (cm)", "worst_error_m", lambda v: f"{100 * v:.1f}"),
        ("Lost runs (%)", "lost", lambda v: f"{100 * v:.0f}"),
        ("Normalised estimation error squared (ideal 3)", "nees", lambda v: f"{v:.3g}"),
    )
    text = "\n\n".join(
        f"## {title}\n\n{table(summary, metric, show)}"
        for title, metric, show in tables
    )
    header = (
        "# Results\n\nMeans over 50 runs of 60 s per condition; the learned model is "
        "also averaged over\nfive training seeds. Written by `scripts/make_figures.py` "
        "from `summary.json`.\n\n"
    )
    (ROOT / "results" / "tables.md").write_text(header + text + "\n")


if __name__ == "__main__":
    main()
