#!/usr/bin/env python3
"""Record the training data, fit the noise models and compare them.

Writes markerloc/models.json and results/training.json. Run from the root of
the repository:

    PYTHONPATH=. python scripts/train_models.py

About 15 minutes on 4 CPU cores. Recorded runs are kept in cache/ and reused.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
from common import ROOT, pool, recordings

from markerloc.detector import FEATURES
from markerloc.noise import FixedNoise, save_models
from markerloc.simulate import (
    GATE_99_9,
    detection_errors,
    metrics,
    run_filter,
)
from markerloc.train import fit_analytic, fit_fixed, fit_network, likelihood_loss

TRAIN_SEEDS = range(10000, 10120)
VALIDATION_SEEDS = range(11000, 11020)
DEVELOPMENT_SEEDS = range(1000, 1020)
NETWORK_SEEDS = range(5)
# Multiples of the median based spread of the errors, for the grid search.
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def data(runs):
    """Features (N, 6) and errors (N, 3) of all detections."""
    features = [
        d.features for r in runs for frame in r.frames.values() for d in frame
    ]
    return np.array(features), np.concatenate([detection_errors(r) for r in runs])


def score(args):
    """Mean position error of the fixed noise over the development runs."""
    runs, noise, gate = args
    return float(
        np.mean(
            [metrics(r, *run_filter(r, noise, gate))["position_rmse_m"] for r in runs]
        )
    )


def tune(workers, runs, spread, gate):
    grid = [
        FixedNoise(*(spread * np.array(s)).tolist()) for s in product(SCALES, repeat=3)
    ]
    scores = list(workers.map(score, [(runs, noise, gate) for noise in grid]))
    best = int(np.argmin(scores))
    ratio = np.array(list(vars(grid[best]).values())) / spread
    at_edge = [
        name
        for name, r in zip(("range", "bearing", "heading"), ratio, strict=True)
        if np.isclose(r, SCALES[0]) or np.isclose(r, SCALES[-1])
    ]
    return grid[best], {"position_rmse_m": scores[best], "at_edge_of_grid": at_edge}


def main():
    with pool() as workers:
        train = data(recordings(workers, "same", TRAIN_SEEDS))
        validation = data(recordings(workers, "same", VALIDATION_SEEDS))
        development = recordings(workers, "same", DEVELOPMENT_SEEDS)
        spread = 1.4826 * np.median(np.abs(data(development)[1]), axis=0)
        fixed, fixed_info = tune(workers, development, spread, None)
        fixed_gate, gate_info = tune(workers, development, spread, GATE_99_9)

    models = {
        "fixed": fixed,
        "fixed_likelihood": fit_fixed(train[1]),
        "analytic": fit_analytic(*train),
    }
    models["learned"] = [fit_network(train, validation, s)[0] for s in NETWORK_SEEDS]
    save_models(models)

    def loss(noise):
        if isinstance(noise, FixedNoise):
            variances = np.diag(noise(None))
        else:
            variances = noise.variances(validation[0])
        return likelihood_loss(validation[1], variances)

    info = {
        "settings": {
            "features": FEATURES,
            "train_seeds": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop],
            "validation_seeds": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop],
            "development_seeds": [DEVELOPMENT_SEEDS.start, DEVELOPMENT_SEEDS.stop],
            "network_seeds": list(NETWORK_SEEDS),
        },
        "train_detections": len(train[1]),
        "validation_detections": len(validation[1]),
        "fixed_tuning": {"std": vars(fixed), **fixed_info},
        "fixed_gate_tuning": {"std": vars(fixed_gate), **gate_info},
        "fixed_likelihood_std": vars(models["fixed_likelihood"]),
        "validation_loss": {
            "fixed": loss(fixed),
            "fixed_likelihood": loss(models["fixed_likelihood"]),
            "analytic": loss(models["analytic"]),
            "learned": [loss(m) for m in models["learned"]],
        },
    }
    Path(ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "training.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
