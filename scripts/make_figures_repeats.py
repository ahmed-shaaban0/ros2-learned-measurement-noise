#!/usr/bin/env python3
"""Figures and tables about repeated errors, from results/part2/.

    PYTHONPATH=. python scripts/make_figures_repeats.py
"""

import json

import numpy as np
from make_figures import AQUA, BLUE, CONDITIONS, GREY, ORANGE, ROOT, plt

OUT = ROOT / "results" / "part2"
FIGURES = ROOT / "docs" / "figures"
TREATMENTS = {
    "fixed_noise": "Fixed noise, likelihood fit",
    "independent": "Learned, independent",
    "scaled": "Learned, scaled",
    "estimated": "(a) kept error estimated",
    "considered": "(b) kept error considered",
    "count": "(c) noise raised by count",
    "spaced": "(d) spaced sightings",
    "intersection": "(e) covariance intersection",
    "signs_flipped": "Control: random signs",
}
INPUTS = {"raw": "as measured", "corrected": "range bias removed"}


def clean(axis, title):
    axis.set_title(title, fontsize=10, color="#191919")
    axis.grid(color="#ececec", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=GREY, labelsize=9)
    for spine in axis.spines.values():
        spine.set_visible(False)


def correlation_figure(repeats, real, path):
    """Correlation of two errors against the travel between them."""
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True, dpi=170)
    lines = (("same", "same marker", BLUE, "-"), ("other", "other marker", ORANGE, "--"))
    middle = np.convolve(repeats["settings"]["travel_edges_m"], [0.5, 0.5], "valid")
    for axis, name in zip(axes, INPUTS, strict=False):
        for which, label, colour, style in lines:
            table = np.array(repeats[name]["correlation"][f"travel_{which}_marker"])
            axis.plot(middle, table[:, 0], style, color=colour, label=label, marker="o",
                      markersize=4)
        clean(axis, f"simulation, {INPUTS[name]}")
    edges = real["settings"]["travel_edges_m"]
    middle = np.convolve(edges, [0.5, 0.5], "valid")
    for which, label, colour, style in lines:
        rows = real["correlation"][f"without_bias/travel/{which}_marker"]
        mean, low, high = np.array([r["range"] for r in rows]).T
        axes[2].plot(middle, mean, style, color=colour, label=label, marker="o",
                     markersize=4)
        axes[2].fill_between(middle, low, high, color=colour, alpha=0.15, linewidth=0)
    clean(axes[2], "real robots, bias by bearing removed")
    for axis in axes:
        axis.set_xscale("log")
        axis.set_ylim(-0.12, 1.0)
        axis.axhline(0, color=GREY, linewidth=0.8)
        axis.set_xlabel("travel between two sightings (m)", fontsize=9, color=GREY)
    for axis, ticks in zip(axes, ([0.1, 1, 10], [0.1, 1, 10], [0.01, 0.1, 1]),
                           strict=True):
        axis.set_xticks(ticks, [str(t) for t in ticks])
        axis.minorticks_off()
    axes[0].set_ylabel("correlation of range errors", fontsize=9, color=GREY)
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def treatment_figure(summary, path):
    """Position error and coverage of every treatment in the mix and in occlusion."""
    shown = [t for t in TREATMENTS if t != "fixed_noise"]
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 7.0), sharey=True, dpi=170)
    looks = {"raw": (ORANGE, "o"), "corrected": (BLUE, "D")}
    for line, condition in zip(axes, ("mix", "occlusion"), strict=True):
        methods = summary[condition]["methods"]
        for axis, metric in zip(line, ("position_rmse_m", "coverage_95"), strict=True):
            for row, treatment in enumerate(shown):
                for shift, (name, (colour, marker)) in zip(
                    (-0.15, 0.15), looks.items(), strict=True
                ):
                    values = methods[f"{name}/{treatment}/0"][metric]
                    mean, low, high = (100 * v for v in values)
                    axis.errorbar(
                        mean,
                        row + shift,
                        xerr=[[mean - low], [high - mean]],
                        fmt=marker,
                        color=colour,
                        markersize=5,
                        linewidth=1.5,
                        label=INPUTS[name] if row == 0 else None,
                    )
        clean(line[0], f"{CONDITIONS[condition]}: position error (cm, log scale)")
        line[0].set_xscale("log")
        line[0].set_xticks([1, 2, 3, 5], ["1", "2", "3", "5"])
        line[0].minorticks_off()
        clean(line[1], f"{CONDITIONS[condition]}: coverage of the 95 % ellipse (%)")
        line[1].axvspan(92, 97, color=AQUA, alpha=0.15, linewidth=0)
        line[1].axvline(95, color=GREY, linestyle="--", linewidth=1)
        line[0].set_yticks(range(len(shown)), [TREATMENTS[t] for t in shown])
        line[0].tick_params(axis="y", labelcolor="#191919")
        line[0].set_ylim(len(shown) - 0.5, -0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def table(summary, name, gate, metric, show):
    lines = [
        "| Method | " + " | ".join(CONDITIONS.values()) + " |",
        "|---" * (len(CONDITIONS) + 1) + "|",
    ]
    for treatment, label in TREATMENTS.items():
        values = [
            summary[c]["methods"][f"{name}/{treatment}/{gate}"][metric][0]
            for c in CONDITIONS
        ]
        lines.append(f"| {label} | " + " | ".join(show(v) for v in values) + " |")
    return "\n".join(lines)


def readme_table(summary):
    """Position error and coverage without gate, as measured."""
    lines = []
    for treatment, label in TREATMENTS.items():
        cells = []
        for condition in ("mix", "occlusion"):
            values = summary[condition]["methods"][f"raw/{treatment}/0"]
            cells.append(f"{100 * values['position_rmse_m'][0]:.2f}")
            mean, low, high = (100 * v for v in values["coverage_95"])
            cells.append(f"{mean:.0f} [{low:.0f}, {high:.0f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    repeats = json.loads((OUT / "repeats.json").read_text())
    real = json.loads((OUT / "real_repeats.json").read_text())
    summary = json.loads((OUT / "repeated_summary.json").read_text())
    correlation_figure(repeats, real, FIGURES / "repeats_correlation.png")
    treatment_figure(summary, FIGURES / "repeats_treatments.png")
    metrics = (
        ("Position error (cm)", "position_rmse_m", lambda v: f"{100 * v:.2f}"),
        ("Coverage of the 95 % ellipse (%)", "coverage_95", lambda v: f"{100 * v:.0f}"),
        ("Heading error (mrad)", "heading_rmse_rad", lambda v: f"{1000 * v:.1f}"),
        ("Worst error of a run (cm)", "worst_error_m", lambda v: f"{100 * v:.1f}"),
        ("Normalised estimation error squared (ideal 3)", "nees", lambda v: f"{v:.3g}"),
        ("Likelihood loss of the true position", "position_nll", lambda v: f"{v:.2f}"),
    )
    parts = [
        "# Repeated errors\n\nMeans over 50 runs of 60 s per condition and five networks."
        "\nWritten by `scripts/make_figures_repeats.py` from `repeated_summary.json`."
    ]
    for name, label in INPUTS.items():
        for gate, with_gate in ((0, "no gate"), (1, "with gate")):
            for title, metric, show in metrics:
                body = table(summary, name, gate, metric, show)
                parts.append(f"## {title}, {label}, {with_gate}\n\n{body}")
    (OUT / "repeated_tables.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
