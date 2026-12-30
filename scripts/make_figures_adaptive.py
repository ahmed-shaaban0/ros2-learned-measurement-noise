#!/usr/bin/env python3
"""Figures and tables about adapting and calibrating, from results/part2/.

    PYTHONPATH=. python scripts/make_figures_adaptive.py
"""

import json

from make_figures import AQUA, BLUE, CONDITIONS, GREY, ORANGE, ROOT, plt
from make_figures_repeats import INPUTS, clean

OUT = ROOT / "results" / "part2"
FIGURES = ROOT / "docs" / "figures"
ALL_CONDITIONS = {**CONDITIONS, "centre": "wrong principal point"}
TREATMENTS = {
    "independent": "Learned, fixed calibration",
    "variational": "Variational scale",
    "residual": "Window scale, residuals",
    "innovation": "Window scale, innovations",
    "focal": "Focal scale as a state",
    "calibration": "Focal scale and principal point",
}
# Treatments in the figure: colour and marker.
SHOWN = {
    "independent": (GREY, "o"),
    "variational": (ORANGE, "s"),
    "residual": ("#eda100", "^"),
    "focal": (BLUE, "D"),
    "calibration": (AQUA, "v"),
}
ROUTE_LOOKS = (
    ("supported_std_unknown_start", "data support, start unknown", GREY, "o"),
    ("supported_std", "data support, start known", BLUE, "D"),
    ("log_focal_std", "filter claims", ORANGE, "s"),
    ("log_focal_rms_error", "actual error (RMS)", "#191919", "x"),
)


def treatment_figure(summary, path):
    """Position error and coverage in every condition, as measured, no gate."""
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 6.0), sharey=True, dpi=170)
    offsets = (-0.3, -0.15, 0.0, 0.15, 0.3)
    metrics = (("position_rmse_m", 100.0), ("coverage_95", 100.0))
    for axis, (metric, factor) in zip(axes, metrics, strict=True):
        for row, condition in enumerate(ALL_CONDITIONS):
            for shift, (treatment, (colour, marker)) in zip(
                offsets, SHOWN.items(), strict=True
            ):
                values = summary[condition]["methods"][f"raw/{treatment}/0"][metric]
                mean, low, high = (factor * v for v in values)
                axis.errorbar(
                    mean,
                    row + shift,
                    xerr=[[mean - low], [high - mean]],
                    fmt=marker,
                    color=colour,
                    markersize=4.5,
                    linewidth=1.3,
                    label=TREATMENTS[treatment] if row == 0 else None,
                )
    clean(axes[0], "position error (cm, log scale)")
    axes[0].set_xscale("log")
    axes[0].set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    axes[0].minorticks_off()
    clean(axes[1], "coverage of the 95 % ellipse (%)")
    axes[1].axvline(95, color=GREY, linestyle="--", linewidth=1)
    axes[0].set_yticks(range(len(ALL_CONDITIONS)), list(ALL_CONDITIONS.values()))
    axes[0].tick_params(axis="y", labelcolor="#191919")
    axes[0].set_ylim(len(ALL_CONDITIONS) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def observability_figure(observed, path):
    """Standard deviation of the focal scale on set routes, true scale 1.05."""
    figure, axis = plt.subplots(figsize=(8.5, 4.0), dpi=170)
    for row, parts in enumerate(observed["routes"].values()):
        values = parts["1.05"]
        for shift, (key, label, colour, marker) in zip(
            (-0.24, -0.08, 0.08, 0.24), ROUTE_LOOKS, strict=True
        ):
            axis.plot(
                100 * values[key],
                row + shift,
                marker,
                color=colour,
                markersize=6,
                label=label if row == 0 else None,
            )
    title = "focal scale after 30 s: standard deviation and error (%)"
    clean(axis, title + ", dashed: before")
    before = 100 * observed["settings"]["focal_std"]
    axis.axvline(before, color=GREY, linestyle="--", linewidth=1)
    axis.set_xscale("log")
    axis.set_xticks([0.05, 0.1, 0.3, 1, 3], ["0.05", "0.1", "0.3", "1", "3"])
    axis.minorticks_off()
    axis.set_yticks(range(len(observed["routes"])), list(observed["routes"]))
    axis.tick_params(axis="y", labelcolor="#191919")
    axis.set_ylim(len(observed["routes"]) - 0.5, -0.5)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path)
    plt.close(figure)


def table(summary, name, gate, metric, show):
    lines = [
        "| Method | " + " | ".join(ALL_CONDITIONS.values()) + " |",
        "|---" * (len(ALL_CONDITIONS) + 1) + "|",
    ]
    for treatment, label in TREATMENTS.items():
        values = [
            summary[c]["methods"][f"{name}/{treatment}/{gate}"][metric][0]
            for c in ALL_CONDITIONS
        ]
        lines.append(f"| {label} | " + " | ".join(show(v) for v in values) + " |")
    return "\n".join(lines)


def readme_table(summary):
    """Position error and coverage in three conditions, as measured, no gate."""
    lines = []
    for treatment, label in TREATMENTS.items():
        cells = []
        for condition in ("same", "dark", "focal"):
            values = summary[condition]["methods"][f"raw/{treatment}/0"]
            cells.append(f"{100 * values['position_rmse_m'][0]:.2f}")
            cells.append(f"{100 * values['coverage_95'][0]:.0f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    summary = json.loads((OUT / "adaptive_summary.json").read_text())
    observed = json.loads((OUT / "observability.json").read_text())
    treatment_figure(summary, FIGURES / "adaptive.png")
    observability_figure(observed, FIGURES / "observability.png")
    metrics = (
        ("Position error (cm)", "position_rmse_m", lambda v: f"{100 * v:.2f}"),
        ("Coverage of the 95 % ellipse (%)", "coverage_95", lambda v: f"{100 * v:.0f}"),
        ("Heading error (mrad)", "heading_rmse_rad", lambda v: f"{1000 * v:.1f}"),
        ("Worst error of a run (cm)", "worst_error_m", lambda v: f"{100 * v:.1f}"),
        ("Normalised estimation error squared (ideal 3)", "nees", lambda v: f"{v:.3g}"),
        ("Likelihood loss of the true position", "position_nll", lambda v: f"{v:.2f}"),
    )
    parts = [
        "# Adapting and calibrating\n\nMeans over 50 runs of 60 s per condition and five"
        " networks.\nWritten by `scripts/make_figures_adaptive.py` from"
        " `adaptive_summary.json`."
    ]
    for name, label in INPUTS.items():
        for gate, with_gate in ((0, "no gate"), (1, "with gate")):
            for title, metric, show in metrics:
                body = table(summary, name, gate, metric, show)
                parts.append(f"## {title}, {label}, {with_gate}\n\n{body}")
    (OUT / "adaptive_tables.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
