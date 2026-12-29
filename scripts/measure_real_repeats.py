#!/usr/bin/env python3
"""How much the errors repeat in real recordings (UTIAS, robots 1 and 3).

Only the robots and recordings meant for fitting are read. Writes
results/part2/real_repeats.json:

    PYTHONPATH=. python scripts/measure_real_repeats.py

One minute with a network connection. The files are kept in cache/utias/.
"""

import json

import numpy as np
from common import CACHE, ROOT
from run_experiments import interval

from markerloc.utias import read_run, sighting_errors, travel

ROBOTS, RECORDINGS = (1, 3), (1, 2, 3)
BEARING_EDGES = (0.0, 0.08, 0.18, 0.28, 0.40, 0.57)  # rad, as in docs/plan2.md
TIME_EDGES = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)  # seconds
TRAVEL_EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)  # metres
CLIP = 3.0  # robust standard deviations


def spread(values):
    return 1.4826 * np.median(np.abs(values - np.median(values, axis=0)), axis=0)


def without_bias(bearing, errors):
    """Take off the median error in every bin of the bearing."""
    bins = np.digitize(np.abs(bearing), BEARING_EDGES[1:-1])
    side = bins * np.sign(bearing)
    result = errors.copy()
    for b in np.unique(side):
        result[side == b] -= np.median(errors[side == b], axis=0)
    return result


def pair_sums(at, ids, errors, edges, same_marker):
    """Sums of products and numbers of pairs per bin, for one run."""
    products, counts = np.zeros((len(edges) - 1, 2)), np.zeros(len(edges) - 1)
    # Sightings are in order of time, so neighbours up to this lag are enough.
    for lag in range(1, 400):
        apart = at[lag:] - at[:-lag]
        keep = (ids[lag:] == ids[:-lag]) == same_marker
        keep &= apart < edges[-1]
        if not np.any(apart < edges[-1]):
            break
        bins = np.searchsorted(edges, apart[keep], side="right") - 1
        for k in range(2):
            product = (errors[lag:, k] * errors[:-lag, k])[keep]
            products[:, k] += np.bincount(bins, product, len(counts))
        counts += np.bincount(bins, minlength=len(counts))
    return products, counts


def neighbour_correlation(runs, longest=2.0):
    """Correlation of range errors of a landmark and its next sighting, not clipped."""
    first, second = [], []
    for run in runs:
        errors, seconds = sighting_errors(run)[:, 0], run.sightings[:, 0]
        for landmark in np.unique(run.ids):
            rows = np.flatnonzero(run.ids == landmark)
            near = np.diff(seconds[rows]) < longest
            first.append(errors[rows[:-1][near]])
            second.append(errors[rows[1:][near]])
    return float(np.corrcoef(np.concatenate(first), np.concatenate(second))[0, 1])


def main():
    runs = {(r, k): read_run(r, k, CACHE / "utias") for r in RECORDINGS for k in ROBOTS}
    checks = {}
    for name in ("before", "after"):
        # "before" keeps the exchanged landmarks of recording 1.
        used = runs
        if name == "before":
            used = {key: read_run(*key, CACHE / "utias", repair=False) for key in runs}
        checks[name] = {
            "sightings_wrong_by_1_m": {
                f"{r}/{k}": int(np.sum(np.abs(sighting_errors(run)[:, 0]) > 1.0))
                for (r, k), run in used.items()
            },
            "neighbour_correlation": neighbour_correlation(used.values()),
        }
    result = {
        "settings": {
            "robots": ROBOTS,
            "recordings": RECORDINGS,
            "time_edges_s": TIME_EDGES,
            "travel_edges_m": TRAVEL_EDGES,
            "bearing_edges_rad": BEARING_EDGES,
            "clip": CLIP,
        },
        "exchanged_landmarks": checks,
        "sightings": {f"{r}/{k}": len(run.ids) for (r, k), run in runs.items()},
        "correlation": {},
    }
    rng = np.random.default_rng(0)
    for name in ("as_measured", "without_bias"):
        for of, edges in (("time", TIME_EDGES), ("travel", TRAVEL_EDGES)):
            for which, same in (("same", True), ("other", False)):
                per_run = []
                for run in runs.values():
                    errors = sighting_errors(run)
                    if name == "without_bias":
                        errors = without_bias(run.sightings[:, 2], errors)
                    errors = np.clip(errors / spread(errors), -CLIP, CLIP)
                    seconds = run.sightings[:, 0]
                    at = seconds if of == "time" else travel(run, seconds)
                    products, counts = pair_sums(at, run.ids, errors, edges, same)
                    counts = np.where(counts > 0, counts, np.nan)
                    per_run.append(products / counts[:, None] / np.mean(errors**2, 0))
                table = np.array(per_run)  # run, bin, (range, bearing)
                result["correlation"][f"{name}/{of}/{which}_marker"] = [
                    {
                        part: interval(table[:, i, k][~np.isnan(table[:, i, k])], rng)
                        for k, part in enumerate(("range", "bearing"))
                    }
                    for i in range(len(edges) - 1)
                ]
    out = ROOT / "results" / "part2" / "real_repeats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(checks, indent=1))
    for name, rows in result["correlation"].items():
        cells = [f"{r['range'][0]:.2f}/{r['bearing'][0]:.2f}" for r in rows]
        print(name, *cells)


if __name__ == "__main__":
    main()
