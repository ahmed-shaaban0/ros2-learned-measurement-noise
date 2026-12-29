from functools import partial

import numpy as np
import pytest
from scipy.stats import chi2

from markerloc.ekf import KalmanFilter, measure
from markerloc.geometry import wrap
from markerloc.repeated import (
    CountFilter,
    IntersectionFilter,
    Repeat,
    RepeatFilter,
    ScaledFilter,
    SpacedFilter,
    fit_repeat,
    wheel_travel,
)
from markerloc.robot import Odometry, drive
from markerloc.world import random_room

REPEAT = Repeat(np.array([0.8, 0.5, 0.6]), np.array([2.0, 1.0, 0.5]))
STD = np.array([0.08, 0.02, 0.10])
START = np.diag([0.05, 0.05, 0.05]) ** 2
FILTER = (0.3, 2e-4, 0.1)  # wheel base, wheel variance, camera offset


class KeptErrors:
    """Errors of variance one that follow a Repeat."""

    def __init__(self, repeat, count, rng):
        self.repeat, self.rng = repeat, rng
        self.kept = rng.normal(size=(count, 3))

    def move(self, travel):
        keep = self.repeat.decay(travel)
        new = self.rng.normal(size=self.kept.shape)
        self.kept = keep * self.kept + np.sqrt(1.0 - keep**2) * new

    def draw(self, i):
        share = self.repeat.share
        new = np.sqrt(1.0 - share) * self.rng.normal(size=3)
        return np.sqrt(share) * self.kept[i] + new


def test_known_correlation_is_recovered():
    rng = np.random.default_rng(0)
    sequences = []
    for _ in range(150):
        travel = np.cumsum(rng.uniform(0.0, 0.12, 60))
        errors = KeptErrors(REPEAT, 1, rng)
        rows = []
        for step in np.diff(travel, prepend=travel[0]):
            errors.move(step)
            rows.append(errors.draw(0))
        sequences.append((travel, np.array(rows)))
    found, gain = fit_repeat(sequences)
    assert np.allclose(found.share, REPEAT.share, atol=0.101)
    # The grid has a factor of 1.26 between two lengths.
    assert np.all(np.abs(np.log(found.length / REPEAT.length)) < 0.5)
    assert np.all(gain > 0.05)


def test_independent_errors_are_seen_as_independent():
    rng = np.random.default_rng(1)
    travel = np.arange(60) * 0.05
    found, gain = fit_repeat([(travel, rng.normal(size=(60, 3))) for _ in range(100)])
    # A kept part that fades between two sightings is the same as none.
    assert np.all(found.share * found.decay(0.05) < 0.1)
    assert np.all(gain < 0.005)


def final_errors(make, runs=150, repeat=REPEAT):
    """Normalised error squared at the end of runs whose errors follow repeat."""
    odometry = Odometry(scale_std=0.0, slip_probability=0.0)
    full, position = [], []
    for seed in range(runs):
        rng = np.random.default_rng([seed, 1])
        room = random_room(rng)
        poses, wheels = drive(room, rng, 10.0, odometry)
        readings = odometry.read(wheels, rng)
        start = poses[0] + rng.multivariate_normal(np.zeros(3), START)
        kalman = make(room.markers)(start, START, *FILTER)
        errors = KeptErrors(repeat, 3, rng)
        for i, (left, right) in enumerate(readings, start=1):
            kalman.predict(left, right)
            errors.move(wheel_travel(*wheels[i - 1]))
            if i % 4 == 0:
                k = rng.integers(3)
                marker = room.markers[k]
                z = measure(poses[i], marker, 0.1) + STD * errors.draw(k)
                kalman.update(z, marker, np.diag(STD**2))
        error = kalman.pose - poses[-1]
        error[2] = wrap(error[2])
        full.append(error @ np.linalg.solve(kalman.covariance, error))
        xy = error[:2]
        position.append(xy @ np.linalg.solve(kalman.covariance[:2, :2], xy))
    return np.mean(full), np.mean(np.array(position) < chi2.ppf(0.95, 2))


@pytest.mark.parametrize("estimate", [True, False])
def test_filter_is_consistent_when_the_repeat_is_known(estimate):
    nees, coverage = final_errors(
        lambda markers: partial(
            RepeatFilter, markers=markers, repeat=REPEAT, estimate=estimate
        )
    )
    low, high = chi2.ppf([0.001, 0.999], 3 * 150) / 150
    assert low < nees < high
    assert coverage == pytest.approx(0.95, abs=0.055)


def test_plain_filter_is_overconfident_when_errors_repeat():
    nees, coverage = final_errors(lambda markers: KalmanFilter)
    assert nees > 6 and coverage < 0.85


def test_intersection_is_cautious_when_errors_repeat():
    nees, coverage = final_errors(lambda markers: IntersectionFilter)
    assert nees < 3 and coverage > 0.95


@pytest.mark.parametrize("estimate", [True, False])
def test_nothing_repeats_gives_the_plain_filter(estimate):
    rng = np.random.default_rng(2)
    room = random_room(rng)
    none = Repeat(np.zeros(3), np.ones(3))
    pose = np.array([2.0, 2.0, 0.3])
    plain = KalmanFilter(pose, START, *FILTER)
    others = [
        RepeatFilter(pose, START, *FILTER, room.markers, none, estimate),
        CountFilter(pose, START, *FILTER, repeat=none),
        SpacedFilter(pose, START, *FILTER, spacing=0.0),
        ScaledFilter(pose, START, *FILTER, factor=1.0),
    ]
    for _ in range(40):
        wheels = rng.uniform(0.0, 0.03, 2)
        marker = room.markers[rng.integers(4)]
        z = measure(pose, marker, 0.1) + rng.normal(0.0, STD)
        for kalman in [plain, *others]:
            kalman.predict(*wheels)
            kalman.update(z, marker, np.diag(STD**2), gate=20.0)
    for kalman in others:
        assert np.allclose(kalman.pose, plain.pose, atol=1e-10)
        assert np.allclose(kalman.covariance, plain.covariance, atol=1e-12)


def test_spaced_filter_waits_and_count_filter_learns_less():
    room = random_room(np.random.default_rng(3))
    marker, other = room.markers[:2]
    pose = np.array([2.0, 2.0, 0.3])
    z, noise = measure(pose, marker, 0.1), np.diag(STD**2)
    spaced = SpacedFilter(pose, START, *FILTER, spacing=0.5)
    assert spaced.update(z, marker, noise)
    assert not spaced.update(z, marker, noise)
    assert spaced.update(measure(pose, other, 0.1), other, noise)
    spaced.predict(0.6, 0.6)
    assert spaced.update(z, marker, noise)

    count = CountFilter(pose, START, *FILTER, repeat=REPEAT)
    plain = KalmanFilter(pose, START, *FILTER)
    for _ in range(10):
        count.update(z, marker, noise)
        plain.update(z, marker, noise)
    assert np.trace(count.covariance) > 1.5 * np.trace(plain.covariance)
