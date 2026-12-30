#!/usr/bin/env python3
"""Online noise scales and calibration states on the test runs.

Reads the settings of the repeated-error scripts and writes to results/part2/:
adaptive_settings.json (chosen on development runs), adaptive_runs.csv.gz (one
line per filtered run), adaptive_summary.json and adaptive_hindsight.json
(every setting on test runs, to show what the choice could have changed):

    PYTHONPATH=. python scripts/compare_adaptive.py

About 90 minutes on 4 cores with an empty cache/. Every finished run is kept in
cache/adaptive/; delete that folder after a change.
"""

import csv
import gzip
import io
import json
from functools import partial

import numpy as np
from common import CACHE, ROOT, cached_recording, pool, recordings
from compare_repeats import load_settings
from run_experiments import METRICS, SEEDS, interval
from train_models import DEVELOPMENT_SEEDS

from markerloc.adapt import InnovationFilter, ResidualFilter, VariationalFilter
from markerloc.bias import correct_range
from markerloc.calibrate import CalibrationFilter
from markerloc.conditions import TEST_CONDITIONS
from markerloc.ekf import KalmanFilter
from markerloc.simulate import GATE_99_9, metrics, position_nll, run_filter

OUT = ROOT / "results" / "part2"
CONDITIONS = (*TEST_CONDITIONS, "centre")
INPUTS = ("raw", "corrected")
FOCAL_STD, CENTRE_STD = 0.03, 0.02  # before the run, fixed in the plan
# Settings of the adaptive filters: name of the argument and the values tried.
GRIDS = {
    "variational": (
        VariationalFilter,
        "forget",
        (0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0),
    ),
    "innovation": (InnovationFilter, "window", (10, 30, 100, 300, 1000)),
    "residual": (ResidualFilter, "window", (10, 30, 100, 300, 1000)),
}
CALIBRATIONS = {
    "focal": {"focal_std": FOCAL_STD},
    "calibration": {"focal_std": FOCAL_STD, "centre_std": CENTRE_STD},
}
PRIORS = {
    "focal_0.01": {"focal_std": 0.01},
    "focal_0.1": {"focal_std": 0.1},
    "calibration_half": {"focal_std": 0.015, "centre_std": 0.01},
    "calibration_double": {"focal_std": 0.06, "centre_std": 0.04},
}
ALL_METRICS = (*METRICS, "position_nll")
# The filter's own numbers at the end of the run, empty where it has none.
ENDS = (
    "log_focal",
    "log_focal_std",
    "centre_shift",
    "centre_shift_std",
    "scale_range",
    "scale_bearing",
    "scale_heading",
)
KEYS = ("condition", "input", "treatment", "gate", "network_seed", "run_seed")
COLUMNS = KEYS + ALL_METRICS + ENDS


def ends(kalman):
    """What the filter estimated besides the pose."""
    if isinstance(kalman, CalibrationFilter):
        values = {"log_focal": kalman.state[3], "centre_shift": kalman.state[4]}
        spread = np.sqrt(np.diag(kalman.full)[3:])
        values["log_focal_std"], values["centre_shift_std"] = spread
        return values
    if hasattr(kalman, "scale"):
        return dict(zip(ENDS[4:], kalman.scale, strict=True))
    return {}


def filter_once(run, noise, gate, make):
    """Metrics of one filtered run, and the filter's other estimates."""
    made = []

    def keep(*args):
        made.append(make(*args))
        return made[-1]

    poses, covariances = run_filter(run, noise, GATE_99_9 if gate else None, keep)
    result = metrics(run, poses, covariances)
    result["position_nll"] = position_nll(run, poses, covariances)
    result.update(ends(made[0]))
    return {k: float(f"{float(v):.6g}") for k, v in result.items()}


def development_score(job):
    """Mean likelihood loss of one setting over the development runs."""
    name, input_name, gate, value = job
    settings, networks = load_settings()
    missing = settings["settings"]["missing_pixels"]
    kind, argument, _ = GRIDS[name]
    make = partial(kind, **{argument: value})
    losses = []
    for seed in DEVELOPMENT_SEEDS:
        run = cached_recording("same", seed)
        if input_name == "corrected":
            run = correct_range(run, missing)
        for noise in networks[input_name]:
            losses.append(filter_once(run, noise, gate, make)["position_nll"])
    return float(np.mean(losses))


def tune(workers):
    """For every input and gate, the best setting of every adaptive filter."""
    recordings(workers, "same", DEVELOPMENT_SEEDS)
    jobs = [
        (name, input_name, gate, value)
        for name, (_, _, values) in GRIDS.items()
        for input_name in INPUTS
        for gate in (0, 1)
        for value in values
    ]
    losses = dict(zip(jobs, workers.map(development_score, jobs), strict=True))
    chosen = {}
    for name, (_, argument, values) in GRIDS.items():
        for input_name in INPUTS:
            for gate in (0, 1):
                scores = [losses[name, input_name, gate, v] for v in values]
                chosen[f"{name}/{input_name}/{gate}"] = {
                    argument: values[int(np.argmin(scores))],
                    "values": values,
                    "losses": scores,
                }
    return chosen


def makers(chosen, input_name, gate):
    result = {"independent": KalmanFilter}
    for name, (kind, argument, _) in GRIDS.items():
        value = chosen[f"{name}/{input_name}/{gate}"][argument]
        result[name] = partial(kind, **{argument: value})
    for name, spread in CALIBRATIONS.items():
        result[name] = partial(CalibrationFilter, **spread)
    return result


def treat_run(condition, seed, recording):
    """All rows of one test run."""
    settings, networks = load_settings()
    missing = settings["settings"]["missing_pixels"]
    chosen = json.loads((OUT / "adaptive_settings.json").read_text())
    runs = {"raw": recording, "corrected": correct_range(recording, missing)}
    rows = []
    for input_name, run in runs.items():
        for gate in (0, 1):
            makes = makers(chosen, input_name, gate)
            for i, noise in enumerate(networks[input_name]):
                for treatment, make in makes.items():
                    values = (condition, input_name, treatment, gate, i, seed)
                    row = dict(zip(KEYS, values, strict=True))
                    row.update(filter_once(run, noise, gate, make))
                    rows.append(row)
    return rows


def hindsight_run(job):
    """Every setting on one test run: raw input, no gate, the first network."""
    condition, seed = job
    noise = load_settings()[1]["raw"][0]
    run = cached_recording(condition, seed)
    result = {}
    for name, (kind, argument, values) in GRIDS.items():
        for value in values:
            make = partial(kind, **{argument: value})
            result[f"{name}/{value}"] = filter_once(run, noise, 0, make)
    for name, spread in PRIORS.items():
        make = partial(CalibrationFilter, **spread)
        result[name] = filter_once(run, noise, 0, make)
    return result


def cached(folder, function, job):
    path = CACHE / folder / f"{job[0]}_{job[1]}.json"
    if path.exists():
        return json.loads(path.read_text())
    result = function(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result))
    part.replace(path)
    return result


def test_rows(job):
    return treat_run(*job, cached_recording(*job))


def per_run(rows, names):
    """(condition, method) -> array (runs, names), network seeds averaged."""
    values = {}
    for r in rows:
        key = (r["condition"], f"{r['input']}/{r['treatment']}/{r['gate']}")
        runs = values.setdefault(key, {})
        runs.setdefault(int(r["run_seed"]), []).append([float(r[n]) for n in names])
    return {
        key: np.array([np.mean(runs[s], axis=0) for s in SEEDS])
        for key, runs in values.items()
    }


def summarise(rows):
    rng = np.random.default_rng(0)
    tables = per_run(rows, ALL_METRICS)

    def over_runs(table):
        return {m: interval(table[:, i], rng) for i, m in enumerate(ALL_METRICS)}

    summary = {}
    for condition in CONDITIONS:
        table = {method: t for (c, method), t in tables.items() if c == condition}
        part = {
            "methods": {method: over_runs(t) for method, t in table.items()},
            "minus_independent": {},
            "ends": {},
        }
        for method, values in table.items():
            input_name, treatment, gate = method.split("/")
            if treatment == "independent":
                continue
            plain = table[f"{input_name}/independent/{gate}"]
            part["minus_independent"][method] = over_runs(values - plain)
        for method in table:
            chosen = [
                r
                for r in rows
                if r["condition"] == condition
                and f"{r['input']}/{r['treatment']}/{r['gate']}" == method
            ]
            names = [n for n in ENDS if chosen[0].get(n) not in (None, "")]
            if names:
                part["ends"][method] = {
                    n: interval(per_run(chosen, [n])[condition, method][:, 0], rng)
                    for n in names
                }
        summary[condition] = part
    return summary


def write_rows(path, rows):
    """A compressed CSV file that is the same for the same rows."""
    text = io.StringIO()
    writer = csv.DictWriter(text, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1) + "\n")


def main():
    with pool() as workers:
        chosen = tune(workers)
        write_json("adaptive_settings.json", chosen)
        for name, part in chosen.items():
            print(name, {k: v for k, v in part.items() if k in ("forget", "window")})
        rows, hindsight = [], {}
        for condition in CONDITIONS:
            recordings(workers, condition, SEEDS)
            jobs = [(condition, seed) for seed in SEEDS]
            run = partial(cached, "adaptive/rows", test_rows)
            rows += [r for part in workers.map(run, jobs) for r in part]
            every = partial(cached, "adaptive/hindsight", hindsight_run)
            results = list(workers.map(every, jobs))
            rng = np.random.default_rng(0)
            hindsight[condition] = {
                name: {
                    m: interval(np.array([r[name][m] for r in results]), rng)
                    for m in ALL_METRICS
                }
                for name in results[0]
            }
            print("filtered", condition, flush=True)
    write_rows(OUT / "adaptive_runs.csv.gz", rows)
    write_json("adaptive_summary.json", summarise(rows))
    write_json("adaptive_hindsight.json", hindsight)


if __name__ == "__main__":
    main()
