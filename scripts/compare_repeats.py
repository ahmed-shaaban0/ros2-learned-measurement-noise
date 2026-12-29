#!/usr/bin/env python3
"""The treatments of repeated errors on the test runs of the first part.

Reads results/part2/repeats.json and writes results/part2/repeated_runs.csv.gz
(one line per filtered run) and results/part2/repeated_summary.json:

    PYTHONPATH=. python scripts/compare_repeats.py [condition ...]

About 40 minutes on 4 cores once the runs are in cache/. Every finished run is
kept in cache/part2/, so the script can be stopped and started again; delete
that folder after a change. With conditions, only those are computed and
nothing is written to results/.
"""

import csv
import gzip
import io
import json
import sys
from functools import partial

import numpy as np
from common import CACHE, ROOT, cached_recording, pool, recordings
from run_experiments import METRICS, SEEDS, interval

from markerloc.bias import correct_range
from markerloc.conditions import TEST_CONDITIONS
from markerloc.ekf import KalmanFilter
from markerloc.noise import FixedNoise, load_models, network_from_dict
from markerloc.repeated import (
    CountFilter,
    IntersectionFilter,
    Repeat,
    RepeatFilter,
    ScaledFilter,
    SpacedFilter,
)
from markerloc.simulate import (
    GATE_99_9,
    flip_signs,
    metrics,
    position_nll,
    run_filter,
)

OUT = ROOT / "results" / "part2"
ALL_METRICS = (*METRICS, "position_nll")
KEYS = ("condition", "input", "treatment", "gate", "network_seed", "run_seed")
TREATMENTS = (
    "independent",
    "scaled",
    "estimated",
    "considered",
    "count",
    "spaced",
    "intersection",
)
INPUTS = ("raw", "corrected")


def load_settings():
    """Networks and fitted settings for both inputs."""
    settings = json.loads((OUT / "repeats.json").read_text())
    stored = json.loads((OUT / "networks_corrected.json").read_text())
    networks = {
        "raw": load_models()["learned"],
        "corrected": [network_from_dict(n) for n in stored],
    }
    return settings, networks


def best_spacing(tuned):
    """The best spacing above zero; zero would be the independent filter."""
    pairs = zip(tuned["spacing_losses"], tuned["spacings"], strict=True)
    return min(p for p in pairs if p[1] > 0)[1]


def makers(repeat, tuned, markers):
    """A function that builds the filter of every treatment."""
    return {
        "independent": KalmanFilter,
        "scaled": partial(ScaledFilter, factor=tuned["factor"]),
        "estimated": partial(RepeatFilter, markers=markers, repeat=repeat),
        "considered": partial(
            RepeatFilter, markers=markers, repeat=repeat, estimate=False
        ),
        "count": partial(CountFilter, repeat=repeat),
        "spaced": partial(SpacedFilter, spacing=best_spacing(tuned)),
        "intersection": IntersectionFilter,
    }


def treat_run(condition, seed, recording):
    """All rows of one test run."""
    settings, networks = load_settings()
    missing = settings["settings"]["missing_pixels"]
    runs = {"raw": recording, "corrected": correct_range(recording, missing)}
    rows = []

    def add(run, name, treatment, gate, network_seed, noise, make):
        poses, covariances = run_filter(run, noise, GATE_99_9 if gate else None, make)
        result = metrics(run, poses, covariances)
        result["position_nll"] = position_nll(run, poses, covariances)
        values = (condition, name, treatment, int(gate), network_seed, seed)
        row = dict(zip(KEYS, values, strict=True))
        row.update({m: float(f"{float(result[m]):.6g}") for m in ALL_METRICS})
        rows.append(row)

    for name, run in runs.items():
        part = settings[name]
        flipped = flip_signs(run, seed)
        fixed = FixedNoise(**part["fixed_likelihood_std"])
        add(run, name, "fixed_noise", False, 0, fixed, KalmanFilter)
        add(run, name, "fixed_noise", True, 0, fixed, KalmanFilter)
        for i, noise in enumerate(networks[name]):
            fit = part["repeat"][i]
            repeat = Repeat(np.array(fit["share"]), np.array(fit["length_m"]))
            for gate in (False, True):
                tuned = dict(part["tuned"]["gate" if gate else "no_gate"])
                tuned["spacings"] = settings["settings"]["spacings_m"]
                makes = makers(repeat, tuned, run.room.markers)
                for treatment in TREATMENTS:
                    add(run, name, treatment, gate, i, noise, makes[treatment])
                # The independent filter if nothing repeated.
                add(flipped, name, "signs_flipped", gate, i, noise, KalmanFilter)
    return rows


def cached_rows(job):
    condition, seed = job
    path = CACHE / "part2" / f"{condition}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = treat_run(condition, seed, cached_recording(condition, seed))
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows))
    return rows


def differences(table, of, minus, rng):
    """Paired difference per metric: mean and 95 % interval over the runs."""
    change = table[of] - table[minus]
    return {m: interval(change[:, i], rng) for i, m in enumerate(ALL_METRICS)}


def explained(table, name, gate, rng):
    """Share of the missing coverage that goes away when nothing repeats."""
    i = ALL_METRICS.index("coverage_95")
    plain = table[f"{name}/independent/{gate}"][:, i]
    flipped = table[f"{name}/signs_flipped/{gate}"][:, i]
    picks = rng.integers(len(plain), size=(10000, len(plain)))
    gap = 0.95 - plain[picks].mean(axis=1)
    share = (flipped - plain)[picks].mean(axis=1) / gap
    low, high = np.percentile(share, [2.5, 97.5])
    mean = (flipped - plain).mean() / (0.95 - plain.mean())
    return {
        "missing_coverage": float(0.95 - plain.mean()),
        "share": [float(mean), float(low), float(high)],
    }


def summarise(rows):
    """Means over runs, with the network seeds averaged within each run."""
    rng = np.random.default_rng(0)
    values = {}
    for r in rows:
        key = (r["condition"], f"{r['input']}/{r['treatment']}/{r['gate']}")
        runs = values.setdefault(key, {})
        runs.setdefault(r["run_seed"], []).append([r[m] for m in ALL_METRICS])
    summary = {}
    for condition in TEST_CONDITIONS:
        table = {
            method: np.array([np.mean(runs[s], axis=0) for s in SEEDS])
            for (c, method), runs in values.items()
            if c == condition
        }
        part = {
            "methods": {
                method: {
                    m: interval(rows[:, i], rng) for i, m in enumerate(ALL_METRICS)
                }
                for method, rows in table.items()
            },
            "minus_independent": {
                method: differences(
                    table, method, f"{method.split('/')[0]}/independent/{method[-1]}", rng
                )
                for method in table
                if "/independent/" not in method
            },
            "corrected_minus_raw": {
                gate: differences(
                    table, f"corrected/independent/{gate}", f"raw/independent/{gate}", rng
                )
                for gate in (0, 1)
            },
        }
        if condition in ("mix", "occlusion", "dark"):
            part["explained_by_repeats"] = {
                f"{name}/{gate}": explained(table, name, gate, rng)
                for name in INPUTS
                for gate in (0, 1)
            }
        summary[condition] = part
    return summary


def write_rows(path, rows):
    """A compressed CSV file that is the same for the same rows."""
    text = io.StringIO()
    writer = csv.DictWriter(text, KEYS + ALL_METRICS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def main():
    conditions = sys.argv[1:] or TEST_CONDITIONS
    rows = []
    with pool() as workers:
        for condition in conditions:
            recordings(workers, condition, SEEDS)
            jobs = [(condition, seed) for seed in SEEDS]
            rows += [r for part in workers.map(cached_rows, jobs) for r in part]
            print("filtered", condition, flush=True)
    if len(conditions) < len(TEST_CONDITIONS):
        return
    write_rows(OUT / "repeated_runs.csv.gz", rows)
    text = json.dumps(summarise(rows), indent=1)
    (OUT / "repeated_summary.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
