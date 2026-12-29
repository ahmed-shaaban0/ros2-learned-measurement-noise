"""Record simulated runs, filter them and measure the error of the estimate.

A run is recorded once (route, wheel readings, detections) and can then be
filtered with any noise model, so that all models see the same data.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import chi2

from .detector import detect
from .ekf import KalmanFilter, measure
from .geometry import Camera, wrap
from .render import Condition, render
from .robot import DT, Odometry, drive
from .world import Room, random_room

CAMERA_EVERY = 4  # one image per four odometry readings: 5 images per second
INITIAL_STD = np.array([0.05, 0.05, 0.05])  # of x, y (m) and heading (rad)
# What the filter assumes for the wheels, m^2 per metre. Larger than the white
# noise of the readings to leave room for slip and wheel radius errors.
FILTER_WHEEL_VARIANCE = 4e-4
GATE_99_9 = float(chi2.ppf(0.999, 3))
LOST = 0.5  # metres


@dataclass(frozen=True)
class Recording:
    room: Room
    camera: Camera
    wheel_base: float
    poses: np.ndarray  # true poses (N + 1, 3)
    readings: np.ndarray  # wheel odometry (N, 2)
    frames: dict  # step number -> list of Detection
    start: np.ndarray  # initial estimate of the filter


@dataclass(frozen=True)
class World:
    """Everything about a run except its images."""

    room: Room
    wheel_base: float
    poses: np.ndarray  # true poses (N + 1, 3)
    readings: np.ndarray  # wheel odometry (N, 2)
    start: np.ndarray  # initial estimate of the filter
    image_seeds: dict  # step number -> seed of the image taken there


def make_world(seed, duration=60.0, odometry=None):
    """Room, route and wheel readings of one run, all set by the seed."""
    odometry = odometry or Odometry()
    seeds = np.random.SeedSequence(seed).spawn(5)
    room_rng, route_rng, wheel_rng, start_rng = map(np.random.default_rng, seeds[:4])
    room = random_room(room_rng)
    poses, wheels = drive(room, route_rng, duration, odometry)
    readings = odometry.read(wheels, wheel_rng)
    steps = range(CAMERA_EVERY, len(wheels) + 1, CAMERA_EVERY)
    image_seeds = dict(zip(steps, seeds[4].spawn(len(steps)), strict=True))
    start = poses[0] + start_rng.normal(0.0, INITIAL_STD)
    return World(room, odometry.wheel_base, poses, readings, start, image_seeds)


def camera_image(world, step, condition, camera):
    """The image the robot takes at one step."""
    turn_rate = wrap(world.poses[step, 2] - world.poses[step - 1, 2]) / DT
    rng = np.random.default_rng(world.image_seeds[step])
    return render(world.room, camera, world.poses[step], condition, rng, turn_rate)


def record(
    seed, condition=None, duration=60.0, camera=None, odometry=None, true_camera=None
):
    """Simulate one run. The same seed gives the same room, route and noise.

    condition is a Condition or a function from the step number to one.
    true_camera takes the images if it differs from the camera that the robot
    assumes (a wrong calibration).
    """
    condition = condition or Condition()
    camera = camera or Camera()
    true_camera = true_camera or camera
    world = make_world(seed, duration, odometry)
    known = {marker.id for marker in world.room.markers}
    frames = {}
    for step in world.image_seeds:
        now = condition(step) if callable(condition) else condition
        frames[step] = detect(camera_image(world, step, now, true_camera), camera, known)
    return Recording(
        world.room,
        camera,
        world.wheel_base,
        world.poses,
        world.readings,
        frames,
        world.start,
    )


def run_filter(recording, noise=None, gate=None, make=KalmanFilter):
    """Estimates (N + 1, 3) and covariances (N + 1, 3, 3).

    Without a noise model the detections are ignored (odometry only). make
    builds the filter from the arguments of KalmanFilter.
    """
    kalman = make(
        recording.start,
        np.diag(INITIAL_STD**2),
        recording.wheel_base,
        FILTER_WHEEL_VARIANCE,
        recording.camera.offset,
    )
    markers = {marker.id: marker for marker in recording.room.markers}
    poses, covariances = [kalman.pose], [kalman.covariance]
    for step, (left, right) in enumerate(recording.readings, start=1):
        kalman.predict(left, right)
        if noise is not None:
            for detection in recording.frames.get(step, []):
                kalman.update(detection.z, markers[detection.id], noise(detection), gate)
        poses.append(kalman.pose)
        covariances.append(kalman.covariance)
    return np.array(poses), np.array(covariances)


def detection_errors(recording):
    """Measured minus true (range, bearing, heading) of every detection."""
    markers = {marker.id: marker for marker in recording.room.markers}
    errors = []
    for step, detections in recording.frames.items():
        for d in detections:
            truth = measure(recording.poses[step], markers[d.id], recording.camera.offset)
            error = d.z - truth
            error[1:] = wrap(error[1:])
            errors.append(error)
    return np.array(errors).reshape(-1, 3)


def metrics(recording, poses, covariances):
    """Error and calibration of one filtered run."""
    error = poses - recording.poses
    error[:, 2] = wrap(error[:, 2])
    distance = np.hypot(error[:, 0], error[:, 1])
    position = error[:, :2]
    solved = np.linalg.solve(covariances[:, :2, :2], position[..., None])[..., 0]
    inside = np.sum(position * solved, axis=1) < chi2.ppf(0.95, 2)
    nees = np.sum(error * np.linalg.solve(covariances, error[..., None])[..., 0], axis=1)
    return {
        "position_rmse_m": float(np.sqrt(np.mean(distance**2))),
        "heading_rmse_rad": float(np.sqrt(np.mean(error[:, 2] ** 2))),
        "worst_error_m": float(distance.max()),
        "coverage_95": float(np.mean(inside)),
        "nees": float(np.mean(nees)),
        "lost": bool(distance.max() > LOST),
    }


def position_nll(recording, poses, covariances):
    """Mean negative log likelihood of the true position (lower is better).

    A proper score: it punishes both a large error and a wrong covariance.
    """
    error = (poses - recording.poses)[:, :2]
    p = covariances[:, :2, :2]
    squared = np.sum(error * np.linalg.solve(p, error[..., None])[..., 0], axis=1)
    return float(np.mean(squared + np.log(np.linalg.det(2.0 * np.pi * p))) / 2.0)


def flip_signs(recording, seed):
    """The same run with the sign of every error drawn at random.

    Every detection keeps the size of its errors, so a wrong variance stays
    wrong, but nothing repeats any more and there is no bias.
    """
    rng = np.random.default_rng([seed, 11])
    markers = {marker.id: marker for marker in recording.room.markers}
    frames = {}
    for step, frame in recording.frames.items():
        frames[step] = []
        for d in frame:
            truth = measure(recording.poses[step], markers[d.id], recording.camera.offset)
            error = d.z - truth
            error[1:] = wrap(error[1:])
            z = truth + rng.choice([-1.0, 1.0], 3) * error
            frames[step].append(replace(d, z=z))
    return replace(recording, frames=frames)
