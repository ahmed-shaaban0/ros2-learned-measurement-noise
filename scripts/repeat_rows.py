#!/usr/bin/env python3
"""Draw stored result rows at random, compute them again and compare them.

    PYTHONPATH=. python scripts/repeat_rows.py [--runs 4] [--seed 0]

Every drawn run is recorded again from its seed, without cache/, in a new
process that computes nothing else. One run is about 15 s.
"""

import argparse
import csv
import gzip
import io
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import compare_adaptive
import cv2
import numpy as np
from common import ROOT
from compare_repeats import ALL_METRICS, KEYS, treat_run
from run_experiments import METRICS, filter_run

from markerloc.conditions import record_condition
from markerloc.noise import FixedNoise

RESULTS = ROOT / "results"
TOLERANCE = 1e-5  # relative; the second part stores six digits


def first_part(condition, seed):
    """Rows of results/experiments.csv for one run."""
    summary = json.loads((RESULTS / "summary.json").read_text())
    training = json.loads((RESULTS / "training.json").read_text())
    stds = summary["condition_statistics_std"]
    statistics = {name: FixedNoise(**std) for name, std in stds.items()}
    gate = FixedNoise(**training["fixed_gate_tuning"]["std"])
    recording = record_condition(condition, seed)
    return filter_run((condition, seed, statistics, gate), recording)


def second_part(condition, seed):
    """Rows of results/part2/repeated_runs.csv.gz for one run."""
    return treat_run(condition, seed, record_condition(condition, seed))


def adaptive(condition, seed):
    """Rows of results/part2/adaptive_runs.csv.gz for one run."""
    return compare_adaptive.treat_run(condition, seed, record_condition(condition, seed))


PARTS = {
    "experiments.csv": (
        first_part,
        ("condition", "method", "network_seed", "run_seed"),
        METRICS,
    ),
    "part2/repeated_runs.csv.gz": (second_part, KEYS, ALL_METRICS),
    "part2/adaptive_runs.csv.gz": (
        adaptive,
        compare_adaptive.KEYS,
        compare_adaptive.ALL_METRICS,
    ),
}


def read(name):
    data = (RESULTS / name).read_bytes()
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    return list(csv.DictReader(io.StringIO(data.decode())))


def again(job):
    """Compute one run and return the number of rows and those that differ."""
    name, condition, seed, stored = job
    cv2.setNumThreads(1)
    function, keys, columns = PARTS[name]
    new = {tuple(str(r[k]) for k in keys): r for r in function(condition, int(seed))}
    old = {tuple(r[k] for k in keys): r for r in stored}
    different = sorted(old.keys() ^ new.keys())
    for key in old.keys() & new.keys():
        a = np.array([float(old[key][c]) for c in columns])
        b = np.array([float(new[key][c]) for c in columns])
        if not np.allclose(a, b, rtol=TOLERANCE, atol=1e-12):
            different.append(key)
    return name, condition, seed, len(old), different


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=4, help="per result file")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    rng = np.random.default_rng(options.seed)
    jobs = []
    for name in PARTS:
        rows = read(name)
        # Drawing rows, not runs, gives every stored row the same chance.
        while len({j[1:3] for j in jobs if j[0] == name}) < options.runs:
            row = rows[rng.integers(len(rows))]
            run = (row["condition"], row["run_seed"])
            if run in {j[1:3] for j in jobs if j[0] == name}:
                continue
            same = [r for r in rows if (r["condition"], r["run_seed"]) == run]
            jobs.append((name, *run, same))
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(mp_context=fresh, max_tasks_per_child=1) as workers:
        failed = 0
        for name, condition, seed, count, different in workers.map(again, jobs):
            print(f"{name} {condition} {seed}: {count} rows, {len(different)} differ")
            for key in different[:5]:
                print("  ", *key)
            failed += len(different)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
