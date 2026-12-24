#!/usr/bin/env python3
"""Tune the fixed noise on development runs and check the filter on other runs.

Writes results/filter_fixed_noise.json and two figures in docs/figures/.
Run from the root of the repository:

    PYTHONPATH=. python scripts/evaluate_filter.py

It takes about 20 minutes on 4 CPU cores.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from markerloc.detector import detect
from markerloc.geometry import Camera
from markerloc.noise import FixedNoise
from markerloc.render import Condition, render
from markerloc.simulate import (
    CAMERA_EVERY,
    FILTER_WHEEL_VARIANCE,
    GATE_99_9,
    detection_errors,
    metrics,
    record,
    run_filter,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DURATION = 60.0
DEVELOPMENT_SEEDS = range(1000, 1020)
CHECK_SEEDS = range(2000, 2020)
# Multiples of the spread of the detection errors tried for each component.
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def record_one(seed):
    cv2.setNumThreads(1)
    return record(seed, Condition(), DURATION)


def robust_std(errors):
    """Standard deviation estimated from the median, so outliers do not set it."""
    return 1.4826 * np.median(np.abs(errors), axis=0)


def score(args):
    """Mean over runs of the position error for one setting of the fixed noise."""
    recordings, stds, gate = args
    noise = FixedNoise(*stds)
    values = [
        metrics(r, *run_filter(r, noise, gate))["position_rmse_m"] for r in recordings
    ]
    return float(np.mean(values))


def tune(pool, recordings, spread, gate):
    """Grid search for the standard deviations with the lowest position error."""
    grid = [spread * np.array(s) for s in product(SCALES, repeat=3)]
    scores = list(pool.map(score, [(recordings, stds, gate) for stds in grid]))
    best = int(np.argmin(scores))
    at_edge = [
        name
        for name, ratio in zip(
            ("range", "bearing", "heading"), grid[best] / spread, strict=True
        )
        if np.isclose(ratio, SCALES[0]) or np.isclose(ratio, SCALES[-1])
    ]
    return FixedNoise(*map(float, grid[best])), scores[best], at_edge


def summarise(recordings, noise, gate):
    runs = [metrics(r, *run_filter(r, noise, gate)) for r in recordings]
    summary = {k: float(np.mean([run[k] for run in runs])) for k in runs[0]}
    summary["worst_error_m"] = float(max(run["worst_error_m"] for run in runs))
    return summary, runs


def draw_camera_view(path):
    """One image from a check run with the detected markers outlined."""
    recording = record_one(CHECK_SEEDS[0])
    step = max(recording.frames, key=lambda s: len(recording.frames[s]))
    image = render(
        recording.room,
        Camera(),
        recording.poses[step],
        Condition(),
        np.random.default_rng(0),
    )
    colour = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for detection in detect(image, Camera()):
        corners = np.int32(np.round(detection.corners))
        cv2.polylines(colour, [corners], True, (0, 140, 255), 2)
        x, y = corners.min(axis=0)
        cv2.putText(
            colour,
            f"id {detection.id}",
            (int(x), int(y) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 140, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), colour)


def draw_route(path, recording, noise):
    """Top view of one run: true route, odometry alone and the filter."""
    odometry, _ = run_filter(recording)
    filtered, _ = run_filter(recording, noise)
    figure, axes = plt.subplots(figsize=(6.4, 5.2), dpi=150)
    room = recording.room
    axes.add_patch(plt.Rectangle((0, 0), room.width, room.depth, fill=False))
    axes.scatter(
        [m.x for m in room.markers],
        [m.y for m in room.markers],
        marker="s",
        color="black",
        s=18,
        label="markers",
        clip_on=False,
        zorder=3,
    )
    for poses, label, colour, style, width in (
        (recording.poses, "true route", "0.6", "-", 4.0),
        (odometry, "odometry only", "#d95f02", "--", 1.5),
        (filtered, "filter with markers", "#1f5fbf", "-", 1.2),
    ):
        axes.plot(poses[:, 0], poses[:, 1], style, color=colour, lw=width, label=label)
    axes.plot(*recording.poses[0, :2], "o", color="black", label="start")
    axes.set_aspect("equal")
    axes.set_xlabel("x (m)")
    axes.set_ylabel("y (m)")
    axes.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main():
    figures = ROOT / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    with ProcessPoolExecutor() as pool:
        development = list(pool.map(record_one, DEVELOPMENT_SEEDS))
        check = list(pool.map(record_one, CHECK_SEEDS))
        errors = np.concatenate([detection_errors(r) for r in development])
        spread = robust_std(errors)
        tuned = {
            "fixed": tune(pool, development, spread, None) + (None,),
            "fixed_gate": tune(pool, development, spread, GATE_99_9) + (GATE_99_9,),
        }

    frames = sum(len(r.frames) for r in development)
    results = {
        "settings": {
            "duration_s": DURATION,
            "images_every_n_readings": CAMERA_EVERY,
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "check_seeds": list(CHECK_SEEDS),
            "condition": asdict(Condition()),
            "filter_wheel_variance": FILTER_WHEEL_VARIANCE,
            "gate": GATE_99_9,
            "grid_scales": SCALES,
        },
        "detections": {
            "per_image": len(errors) / frames,
            "robust_std_range_bearing_heading": spread.tolist(),
            "rms_range_bearing_heading": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
        },
        "methods": {},
    }
    models = {"odometry_only": (None, None)}
    for name, (noise, value, at_edge, gate) in tuned.items():
        models[name] = (noise, gate)
        results[name + "_tuning"] = {
            "std": asdict(noise),
            "development_position_rmse_m": value,
            "at_edge_of_grid": at_edge,
        }
    for name, (noise, gate) in models.items():
        summary, runs = summarise(check, noise, gate)
        results["methods"][name] = {"mean": summary, "runs": runs}

    path = ROOT / "results" / "filter_fixed_noise.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    draw_camera_view(figures / "camera_view.png")
    draw_route(figures / "route.png", check[0], tuned["fixed"][0])

    print(json.dumps(results["detections"], indent=1))
    for name in models:
        if name in tuned:
            print(name, results[name + "_tuning"])
        print(name, results["methods"][name]["mean"])


if __name__ == "__main__":
    main()
