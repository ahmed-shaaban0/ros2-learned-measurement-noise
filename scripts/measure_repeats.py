#!/usr/bin/env python3
"""How much detection errors repeat, and the settings of the treatments.

Uses training, validation and development runs only. Writes
results/part2/repeats.json and results/part2/networks_corrected.json:

    PYTHONPATH=. python scripts/measure_repeats.py

A few minutes once the runs are in cache/, else about 15 more.
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
from common import ROOT, pool, recordings
from train_models import (
    DEVELOPMENT_SEEDS,
    NETWORK_SEEDS,
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    data,
)

from markerloc.bias import SIZE, correct_range, fit_missing_pixels
from markerloc.noise import load_models, network_to_dict
from markerloc.repeated import (
    ScaledFilter,
    SpacedFilter,
    fit_repeat,
    wheel_travel,
)
from markerloc.robot import DT
from markerloc.simulate import GATE_99_9, detection_errors, position_nll, run_filter
from markerloc.train import fit_fixed, fit_network, likelihood_loss

OUT = ROOT / "results" / "part2"
FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)  # of the variance
SPACINGS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0)  # metres of travel
TRAVEL_EDGES = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0, 8.0, 12.0)  # metres
TIME_EDGES = (0.0, 0.3, 0.6, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0)  # seconds
CLIP = 3.0  # standard deviations


def standardised(recording, noise):
    """Per detection: step, travel, marker id, errors over predicted deviation."""
    steps = [s for s, frame in recording.frames.items() for _ in frame]
    found = [d for frame in recording.frames.values() for d in frame]
    travel = np.cumsum([0.0] + [wheel_travel(*r) for r in recording.readings])
    variances = noise.variances(np.array([d.features for d in found]))
    return (
        np.array(steps),
        travel[steps],
        np.array([d.id for d in found]),
        detection_errors(recording) / np.sqrt(variances),
    )


def sequences(runs, noise):
    """The travel and the errors of every marker in every run."""
    result = []
    for run in runs:
        _, travel, ids, errors = standardised(run, noise)
        result += [(travel[ids == i], errors[ids == i]) for i in np.unique(ids)]
    return result


def correlation(rows, of, edges, same_marker, clip=np.inf):
    """Mean product of two errors in bins of their distance, over the mean square.

    The mean is not taken off, so a common bias counts as correlation. Returns
    one list (range, bearing, heading) per bin.
    """
    products, counts = np.zeros((len(edges) - 1, 3)), np.zeros(len(edges) - 1)
    square, count = np.zeros(3), 0
    for steps, travel, ids, errors in rows:
        errors = np.clip(errors, -clip, clip)
        at = travel if of == "travel" else steps * DT
        i, j = np.triu_indices(len(at), 1)
        keep = (steps[i] != steps[j]) & ((ids[i] == ids[j]) == same_marker)
        i, j = i[keep], j[keep]
        bins = np.searchsorted(edges, np.abs(at[j] - at[i]), side="right") - 1
        inside = bins < len(counts)
        for k in range(3):
            product = (errors[i, k] * errors[j, k])[inside]
            products[:, k] += np.bincount(bins[inside], product, len(counts))
        counts += np.bincount(bins[inside], minlength=len(counts))
        square += (errors**2).sum(axis=0)
        count += len(errors)
    return (products / counts[:, None] / (square / count)).tolist()


def fit_one(args):
    """Repeat of one network on training data, and on validation as a check."""
    noise, train, validation = args
    fitted, gain = fit_repeat(sequences(train, noise))
    check, _ = fit_repeat(sequences(validation, noise))
    return {
        "share": fitted.share.tolist(),
        "length_m": fitted.length.tolist(),
        "gain_per_detection": gain.tolist(),
        "validation_share": check.share.tolist(),
        "validation_length_m": check.length.tolist(),
    }


def score(args):
    """Mean likelihood loss of the true position over the development runs."""
    runs, networks, gate, make = args
    losses = [
        position_nll(r, *run_filter(r, noise, gate, make))
        for noise in networks
        for r in runs
    ]
    return float(np.mean(losses))


def tune(workers, runs, networks):
    """The best factor and spacing, without and with the gate."""
    result = {}
    for name, gate in (("no_gate", None), ("gate", GATE_99_9)):
        makes = [partial(ScaledFilter, factor=f) for f in FACTORS]
        makes += [partial(SpacedFilter, spacing=s) for s in SPACINGS]
        jobs = [(runs, networks, gate, make) for make in makes]
        losses = list(workers.map(score, jobs))
        factor, spacing = losses[: len(FACTORS)], losses[len(FACTORS) :]
        result[name] = {
            "factor": FACTORS[int(np.argmin(factor))],
            "factor_losses": factor,
            "spacing_m": SPACINGS[int(np.argmin(spacing))],
            "spacing_losses": spacing,
        }
    return result


def error_statistics(runs):
    """Size and bias of the errors, not divided by anything."""
    errors = np.concatenate([detection_errors(r) for r in runs])
    return {
        "mean": errors.mean(axis=0).tolist(),
        "median": np.median(errors, axis=0).tolist(),
        "median_abs": np.median(np.abs(errors), axis=0).tolist(),
        "rms": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with pool() as workers:
        train = recordings(workers, "same", TRAIN_SEEDS)
        validation = recordings(workers, "same", VALIDATION_SEEDS)
        development = recordings(workers, "same", DEVELOPMENT_SEEDS)

        features, errors = data(train)
        ranges = np.array([d.z[0] for r in train for f in r.frames.values() for d in f])
        missing = fit_missing_pixels(features[:, SIZE], ranges, errors[:, 0])
        inputs = {"raw": (train, validation, development)}
        inputs["corrected"] = tuple(
            [correct_range(r, missing) for r in runs] for runs in inputs["raw"]
        )
        networks = {"raw": load_models()["learned"]}
        train_data, validation_data = (data(runs) for runs in inputs["corrected"][:2])
        fit = partial(fit_network, train_data, validation_data)
        networks["corrected"] = [n for n, _ in workers.map(fit, NETWORK_SEEDS)]
        text = json.dumps([network_to_dict(n) for n in networks["corrected"]])
        Path(OUT / "networks_corrected.json").write_text(text + "\n")
        print("networks fitted", flush=True)

        result = {
            "settings": {
                "missing_pixels": missing,
                "travel_edges_m": TRAVEL_EDGES,
                "time_edges_s": TIME_EDGES,
                "clip": CLIP,
                "factors": FACTORS,
                "spacings_m": SPACINGS,
            }
        }
        for name, (runs, check, tuning) in inputs.items():
            jobs = [(n, runs, check) for n in networks[name]]
            check_data = data(check)
            variances = [n.variances(check_data[0]) for n in networks[name]]
            rows = [standardised(r, networks[name][0]) for r in runs]
            shapes = {
                f"{of}_{which}_marker{suffix}": correlation(rows, of, edges, same, clip)
                for of, edges in (("travel", TRAVEL_EDGES), ("time", TIME_EDGES))
                for which, same in (("same", True), ("other", False))
                for suffix, clip in (("", np.inf), ("_clipped", CLIP))
            }
            print(name, "correlation measured", flush=True)
            result[name] = {
                "errors": error_statistics(runs),
                "fixed_likelihood_std": vars(fit_fixed(data(runs)[1])),
                "validation_loss": [likelihood_loss(check_data[1], v) for v in variances],
                "correlation": shapes,
                "repeat": list(workers.map(fit_one, jobs)),
                "tuned": tune(workers, tuning, networks[name]),
            }
            print(name, json.dumps(result[name]["repeat"][0]), flush=True)
            print(name, json.dumps(result[name]["tuned"]), flush=True)
    (OUT / "repeats.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
