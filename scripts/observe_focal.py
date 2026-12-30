#!/usr/bin/env python3
"""On which routes the focal scale can be observed.

Simulates measurements on set routes, without images: the measurement model of
markerloc/calibrate.py plus independent noise that the filter knows. Writes
results/part2/observability.json:

    PYTHONPATH=. python scripts/observe_focal.py

A few minutes on 4 cores.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from common import ROOT

from markerloc.calibrate import CalibrationFilter, distort
from markerloc.ekf import measure, measurement_jacobian, motion_jacobians
from markerloc.geometry import wrap
from markerloc.robot import DT, Odometry, drive, motion
from markerloc.simulate import CAMERA_EVERY, FILTER_WHEEL_VARIANCE, INITIAL_STD
from markerloc.world import Marker, random_room

SECONDS = 30.0
TRIALS = 200
NOISE_STD = np.array([0.02, 0.0005, 0.05])  # range (m), bearing and heading (rad)
FOCAL_STD = 0.03
OFFSET = 0.10
VIEW = 0.5  # half angle of view, rad
FAR = 5.0  # metres
ROUTES = (
    "still, one marker ahead",
    "still, one marker to the side",
    "still, three markers",
    "turning on the spot, one marker",
    "driving at one marker",
    "random route, 16 markers",
)


def facing_back(i, x, y):
    """A marker at (x, y) that faces the origin."""
    return Marker(i, x, y, 0.3, float(np.arctan2(-y, -x)))


def route(name, rng):
    """True poses (N + 1, 3), true wheel distances (N, 2) and the markers."""
    base = Odometry().wheel_base
    steps = int(round(SECONDS / DT))
    if name == "random route, 16 markers":
        room = random_room(rng)
        poses, wheels = drive(room, rng, SECONDS, Odometry())
        return poses, wheels, room.markers
    markers = [facing_back(0, 4.0, 0.0)]
    if name == "still, one marker to the side":
        markers = [facing_back(0, 4.0 * np.cos(0.35), 4.0 * np.sin(0.35))]
    if name == "still, three markers":
        angles = (-0.35, 0.05, 0.35)
        markers = [
            facing_back(i, r * np.cos(a), r * np.sin(a))
            for i, (a, r) in enumerate(zip(angles, (3.0, 4.0, 3.5), strict=True))
        ]
    wheels = np.zeros((steps, 2))
    if name == "turning on the spot, one marker":
        # A sweep of 0.35 rad to each side, so that the marker stays in view.
        heading = 0.35 * np.sin(2.0 * np.pi * np.arange(steps + 1) * DT / 8.0)
        half = np.diff(heading) * base / 2.0
        wheels = np.stack([-half, half], axis=1)
    if name == "driving at one marker":
        wheels[:] = 0.1 * DT  # 0.1 m/s: from 4 m to 1 m
    poses = [np.zeros(3)]
    for left, right in wheels:
        poses.append(motion(poses[-1], left, right, base))
    return np.array(poses), wheels, markers


def visible(z, pose, marker):
    """Within the view, close enough, and seen from the front."""
    camera = pose[:2] + OFFSET * np.array([np.cos(pose[2]), np.sin(pose[2])])
    towards = camera - np.array([marker.x, marker.y])
    normal = np.array([np.cos(marker.yaw), np.sin(marker.yaw)])
    front = normal @ towards > 0.5 * np.linalg.norm(towards)
    return front and abs(z[1]) < VIEW and z[0] < FAR


def supported_std(poses, wheels, markers, scale, start_std):
    """The standard deviation of the log focal scale that the run supports.

    The covariance recursion of the filter with every derivative taken at the
    true state, which the filter itself does not know. start_std is the
    uncertainty of the pose at the start; a large one leaves the route and the
    markers as the only source of information.
    """
    base = Odometry().wheel_base
    full = np.diag([*start_std**2, FOCAL_STD**2])
    for step, (left, right) in enumerate(wheels, start=1):
        f, g = motion_jacobians(poses[step - 1], left, right, base)
        grow = np.eye(4)
        grow[:3, :3] = f
        full = grow @ full @ grow.T
        q = np.diag(FILTER_WHEEL_VARIANCE * np.abs([left, right]))
        full[:3, :3] += g @ q @ g.T
        if step % CAMERA_EVERY:
            continue
        for marker in markers:
            z = measure(poses[step], marker, OFFSET)
            if not visible(z, poses[step], marker):
                continue
            _, by_z, by_camera = distort(z, np.log(scale), 0.0)
            by_pose = by_z @ measurement_jacobian(poses[step], marker, OFFSET)
            h = np.hstack([by_pose, by_camera[:, :1]])
            s = h @ full @ h.T + np.diag(NOISE_STD**2)
            full = full - full @ h.T @ np.linalg.solve(s, h @ full)
            full = (full + full.T) / 2.0
    return float(np.sqrt(full[3, 3]))


def trial(name, scale, seed):
    """One run filtered with and without the focal scale as a state."""
    rng = np.random.default_rng([seed, ROUTES.index(name)])
    poses, wheels, markers = route(name, rng)
    readings = Odometry().read(wheels, rng)
    start = poses[0] + rng.normal(0.0, INITIAL_STD)
    filters = {
        key: CalibrationFilter(
            start,
            np.diag(INITIAL_STD**2),
            Odometry().wheel_base,
            FILTER_WHEEL_VARIANCE,
            OFFSET,
            focal_std=std,
        )
        for key, std in (("plain", 0.0), ("focal", FOCAL_STD))
    }
    noise = np.diag(NOISE_STD**2)
    seen = 0
    errors = {key: [] for key in filters}
    inside = {key: [] for key in filters}
    for step, (left, right) in enumerate(readings, start=1):
        for kalman in filters.values():
            kalman.predict(left, right)
        if step % CAMERA_EVERY == 0:
            for marker in markers:
                z = measure(poses[step], marker, OFFSET)
                if not visible(z, poses[step], marker):
                    continue
                z = distort(z, np.log(scale), 0.0)[0] + rng.normal(0.0, NOISE_STD)
                z[1:] = wrap(z[1:])
                seen += 1
                for kalman in filters.values():
                    kalman.update(z, marker, noise)
        for key, kalman in filters.items():
            error = kalman.pose[:2] - poses[step][:2]
            errors[key].append(error @ error)
            solved = np.linalg.solve(kalman.covariance[:2, :2], error)
            inside[key].append(error @ solved < 5.991)  # 95 % of chi-square, 2
    focal = filters["focal"]
    result = {
        "sightings": seen,
        "log_focal_error": float(focal.state[3] - np.log(scale)),
        "log_focal_std": float(np.sqrt(focal.full[3, 3])),
    }
    for key, start_std in (("", INITIAL_STD), ("_unknown_start", np.full(3, 10.0))):
        result[f"supported_std{key}"] = supported_std(
            poses, wheels, markers, scale, start_std
        )
    for key in filters:
        result[f"{key}_position_rmse_m"] = float(np.sqrt(np.mean(errors[key])))
        result[f"{key}_coverage_95"] = float(np.mean(inside[key]))
    return result


def main():
    result = {
        "settings": {
            "seconds": SECONDS,
            "trials": TRIALS,
            "noise_std": NOISE_STD.tolist(),
            "focal_std": FOCAL_STD,
        },
        "routes": {},
    }
    with ProcessPoolExecutor(2) as workers:
        for name in ROUTES:
            result["routes"][name] = {}
            for scale in (1.0, 1.05):
                run = partial(trial, name, scale)
                rows = list(workers.map(run, range(TRIALS), chunksize=10))
                table = {k: np.array([r[k] for r in rows]) for k in rows[0]}
                part = {k: float(np.mean(v)) for k, v in table.items()}
                error = table["log_focal_error"]
                part["log_focal_rms_error"] = float(np.sqrt(np.mean(error**2)))
                result["routes"][name][str(scale)] = part
                print(name, scale, {k: round(v, 4) for k, v in part.items()}, flush=True)
    path = ROOT / "results" / "part2" / "observability.json"
    path.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
