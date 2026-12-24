import numpy as np
import pytest
from scipy.stats import chi2

from markerloc.ekf import (
    KalmanFilter,
    measure,
    measurement_jacobian,
    motion_jacobians,
)
from markerloc.geometry import wrap
from markerloc.robot import DT, Odometry, drive, motion
from markerloc.world import random_room


def numeric_jacobian(function, at, angles=(), step=1e-6):
    columns = []
    for i in range(len(at)):
        delta = np.zeros(len(at))
        delta[i] = step
        difference = function(at + delta) - function(at - delta)
        for k in angles:
            difference[k] = wrap(difference[k])
        columns.append(difference / (2 * step))
    return np.stack(columns, axis=1)


def test_motion_jacobians_match_finite_differences():
    rng = np.random.default_rng(0)
    for _ in range(50):
        pose = rng.uniform([-3, -3, -3.1], [3, 3, 3.1])
        wheels = rng.uniform(-0.1, 0.1, 2)
        by_pose, by_wheels = motion_jacobians(pose, *wheels, 0.3)
        numeric = numeric_jacobian(lambda p, w=wheels: motion(p, *w, 0.3), pose, (2,))
        assert np.allclose(by_pose, numeric, atol=1e-6)
        numeric = numeric_jacobian(lambda w, p=pose: motion(p, *w, 0.3), wheels, (2,))
        assert np.allclose(by_wheels, numeric, atol=1e-6)


def test_measurement_jacobian_matches_finite_differences():
    rng = np.random.default_rng(1)
    for seed in range(20):
        room = random_room(np.random.default_rng(seed))
        marker = room.markers[seed % len(room.markers)]
        pose = rng.uniform([0.5, 0.5, -3.1], [3.0, 3.0, 3.1])
        numeric = numeric_jacobian(
            lambda p, m=marker: measure(p, m, 0.1), pose, angles=(1, 2)
        )
        assert np.allclose(measurement_jacobian(pose, marker, 0.1), numeric, atol=1e-5)


def nees_of_runs(assumed_noise_scale, runs=200):
    """Final normalised error squared of filters on runs with known Gaussian noise."""
    odometry = Odometry(scale_std=0.0, slip_probability=0.0)
    std = np.array([0.08, 0.02, 0.10])
    initial = np.diag([0.05, 0.05, 0.05]) ** 2
    full, position = [], []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        room = random_room(rng)
        poses, wheels = drive(room, rng, 15.0, odometry)
        readings = odometry.read(wheels, rng)
        start = poses[0] + rng.multivariate_normal(np.zeros(3), initial)
        kalman = KalmanFilter(start, initial, 0.3, odometry.variance, 0.1)
        for i, (left, right) in enumerate(readings, start=1):
            kalman.predict(left, right)
            if i % int(0.5 / DT) == 0:
                marker = room.markers[rng.integers(len(room.markers))]
                z = measure(poses[i], marker, 0.1) + rng.normal(0.0, std)
                noise = np.diag((assumed_noise_scale * std) ** 2)
                kalman.update(z, marker, noise)
        error = kalman.pose - poses[-1]
        error[2] = wrap(error[2])
        full.append(error @ np.linalg.solve(kalman.covariance, error))
        xy = error[:2]
        position.append(xy @ np.linalg.solve(kalman.covariance[:2, :2], xy))
    return np.array(full), np.array(position)


def test_filter_is_consistent_when_the_noise_is_known():
    full, position = nees_of_runs(1.0)
    # The mean of 200 chi-square values with 3 degrees of freedom.
    low, high = chi2.ppf([0.001, 0.999], 3 * len(full)) / len(full)
    assert low < full.mean() < high
    assert np.mean(position < chi2.ppf(0.95, 2)) == pytest.approx(0.95, abs=0.045)


def test_filter_is_overconfident_when_told_too_little_noise():
    full, position = nees_of_runs(1.0 / 3.0)
    assert full.mean() > 6
    assert np.mean(position < chi2.ppf(0.95, 2)) < 0.8


def test_gate_rejects_an_outlier():
    room = random_room(np.random.default_rng(0))
    marker = room.markers[0]
    pose = np.array([2.0, 2.0, 0.3])
    kalman = KalmanFilter(pose, np.eye(3) * 0.01, 0.3, 2e-4, 0.1)
    noise = np.diag([0.05, 0.02, 0.1]) ** 2
    good = measure(pose, marker, 0.1)
    assert not kalman.update(good + [1.0, 0, 0], marker, noise, gate=16.3)
    assert np.array_equal(kalman.pose, pose)
    assert kalman.update(good, marker, noise, gate=16.3)
    assert np.trace(kalman.covariance) < 0.03


def test_routes_stay_in_the_room_and_odometry_slips_forward():
    rng = np.random.default_rng(3)
    room = random_room(rng)
    poses, wheels = drive(room, rng, 60.0, Odometry())
    assert poses[:, 0].min() > 0.2 and poses[:, 0].max() < room.width - 0.2
    assert poses[:, 1].min() > 0.2 and poses[:, 1].max() < room.depth - 0.2
    slipping = Odometry(variance=0.0, scale_std=0.0, slip_probability=0.5)
    readings = slipping.read(wheels, rng)
    assert np.all(np.abs(readings) >= np.abs(wheels) - 1e-12)
    assert np.abs(readings).sum() > 1.1 * np.abs(wheels).sum()
