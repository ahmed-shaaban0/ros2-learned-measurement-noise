#!/usr/bin/env python3
"""Every noise model on every test condition, on the same runs.

Reads markerloc/models.json and writes results/experiments.csv (one line per
filtered run), results/detections.csv and results/summary.json. Run from the
root of the repository after scripts/train_models.py:

    PYTHONPATH=. python scripts/run_experiments.py

About 30 minutes on 4 CPU cores. Recorded runs are kept in cache/ and reused.
"""

import csv
import json

import numpy as np
from common import ROOT, cached_recording, pool, recordings

from markerloc.conditions import TEST_CONDITIONS, schedule
from markerloc.noise import FixedNoise, load_models
from markerloc.simulate import GATE_99_9, detection_errors, metrics, run_filter
from markerloc.train import fit_fixed

SEEDS = range(20000, 20050)
DURATION = 60.0
METRICS = (
    "position_rmse_m",
    "heading_rmse_rad",
    "worst_error_m",
    "coverage_95",
    "nees",
    "lost",
)
# Differences between two methods on the same runs.
PAIRS = (
    ("learned", "fixed"),
    ("learned", "analytic"),
    ("learned", "fixed_likelihood"),
    ("analytic", "fixed"),
    ("learned_gate", "learned"),
    ("fixed_gate", "fixed"),
)
BOOTSTRAP_SAMPLES = 10000


def kinds_of(condition, recording, seed):
    """For every detection, the name of the pure condition it was made in."""
    if condition != "mix":
        return {id(d): condition for f in recording.frames.values() for d in f}
    at = schedule("mix", seed, DURATION)
    pure = {
        name: schedule(name, seed, DURATION)(1)
        for name in ("same", "blur", "dark", "occlusion")
    }
    names = {}
    for step, frame in recording.frames.items():
        name = next(n for n, c in pure.items() if c == at(step))
        names.update({id(d): name for d in frame})
    return names


def filter_run(args, recording=None):
    """All methods on one run."""
    condition, seed, statistics, fixed_gate = args
    recording = recording or cached_recording(condition, seed)
    models = load_models()
    kinds = kinds_of(condition, recording, seed)

    def condition_statistics(detection):
        return statistics[kinds[id(detection)]](detection)

    methods = [
        ("odometry", 0, None, None),
        ("fixed", 0, models["fixed"], None),
        ("fixed_gate", 0, fixed_gate, GATE_99_9),
        ("fixed_likelihood", 0, models["fixed_likelihood"], None),
        ("analytic", 0, models["analytic"], None),
        ("condition_statistics", 0, condition_statistics, None),
    ]
    for i, network in enumerate(models["learned"]):
        methods.append(("learned", i, network, None))
        methods.append(("learned_gate", i, network, GATE_99_9))
    rows = []
    for method, network_seed, noise, gate in methods:
        result = metrics(recording, *run_filter(recording, noise, gate))
        rows.append(
            {
                "condition": condition,
                "method": method,
                "network_seed": network_seed,
                "run_seed": seed,
                **result,
                "lost": int(result["lost"]),
            }
        )
    return rows


def interval(values, rng):
    """Mean and 95 % bootstrap interval over the runs."""
    picks = rng.integers(len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return [float(values.mean()), float(low), float(high)]


def summarise(rows):
    """Per condition and method, with the network seeds averaged in each run."""
    rng = np.random.default_rng(0)
    values = {}
    for row in rows:
        key = (row["condition"], row["method"], row["run_seed"])
        values.setdefault(key, []).append([row[m] for m in METRICS])
    summary = {}
    for condition in TEST_CONDITIONS:
        methods = {r["method"]: None for r in rows}
        per_run = {
            method: np.array(
                [np.mean(values[condition, method, s], axis=0) for s in SEEDS]
            )
            for method in methods
        }
        summary[condition] = {
            "methods": {
                method: {
                    name: interval(table[:, i], rng) for i, name in enumerate(METRICS)
                }
                for method, table in per_run.items()
            },
            "differences": {
                f"{a} - {b}": {
                    name: interval(per_run[a][:, i] - per_run[b][:, i], rng)
                    for i, name in enumerate(METRICS)
                }
                for a, b in PAIRS
            },
        }
    return summary


def detection_statistics(condition, runs, models):
    """How large the errors are and how well each model predicts their size."""
    errors = np.concatenate([detection_errors(r) for r in runs])
    features = np.array(
        [d.features for r in runs for f in r.frames.values() for d in f]
    )
    row = {
        "condition": condition,
        "detections_per_image": len(errors) / sum(len(r.frames) for r in runs),
    }
    squared = errors**2
    predicted = {
        "fixed": np.diag(models["fixed"](None))[None],
        "analytic": models["analytic"].variances(features),
        "learned": models["learned"][0].variances(features),
    }
    for i, part in enumerate(("range", "bearing", "heading")):
        row[f"rms_{part}"] = float(np.sqrt(squared[:, i].mean()))
        row[f"median_abs_{part}"] = float(np.median(np.abs(errors[:, i])))
        for name, variance in predicted.items():
            # Median of error^2 / variance; 0.455 if the prediction is right.
            ratio = squared[:, i] / variance[:, i]
            row[f"median_ratio_{name}_{part}"] = float(np.median(ratio))
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    models = load_models()
    training = json.loads((ROOT / "results" / "training.json").read_text())
    fixed_gate = FixedNoise(**training["fixed_gate_tuning"]["std"])
    results = ROOT / "results"

    with pool() as workers:
        statistics, table = {}, []
        for condition in TEST_CONDITIONS:
            runs = recordings(workers, condition, SEEDS)
            statistics[condition] = fit_fixed(
                np.concatenate([detection_errors(r) for r in runs])
            )
            table.append(detection_statistics(condition, runs, models))
        write_csv(results / "detections.csv", table)
        jobs = [
            (condition, seed, statistics, fixed_gate)
            for condition in TEST_CONDITIONS
            for seed in SEEDS
        ]
        rows = [row for part in workers.map(filter_run, jobs) for row in part]

    write_csv(results / "experiments.csv", rows)
    summary = {
        "settings": {
            "run_seeds": [SEEDS.start, SEEDS.stop],
            "duration_s": DURATION,
            "gate": GATE_99_9,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "values": "mean, low and high end of the 95 % interval",
        },
        "condition_statistics_std": {k: vars(v) for k, v in statistics.items()},
        "conditions": summarise(rows),
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for condition, part in summary["conditions"].items():
        print(condition)
        for method, m in part["methods"].items():
            print(
                f"  {method:22s} pos {m['position_rmse_m'][0]:.4f}"
                f" head {m['heading_rmse_rad'][0]:.4f}"
                f" cov {m['coverage_95'][0]:.3f} nees {m['nees'][0]:.1f}"
                f" lost {m['lost'][0]:.2f}"
            )


if __name__ == "__main__":
    main()
