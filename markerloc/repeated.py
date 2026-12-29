"""Errors that repeat: a marker seen again from almost the same place.

The error of a detection, divided by the predicted standard deviation, is split
into a part that a marker keeps for a while and a part that is new every time:

    error / std = sqrt(share) * kept + sqrt(1 - share) * new

Both parts have variance one. The kept part belongs to one marker and one
component (range, bearing, relative heading) and is a first-order Gauss-Markov
process: its correlation falls as exp(-travel / length). The travel is the mean
distance that the two wheels turned, so turning on the spot counts as well.
"""

from dataclasses import dataclass

import numpy as np

from .ekf import KalmanFilter, measure, measurement_jacobian, motion_jacobians
from .geometry import wrap
from .robot import motion

SHARES = np.append(np.arange(0.0, 0.96, 0.05), [0.97, 0.99])
LENGTHS = np.geomspace(0.01, 100.0, 41)  # up to longer than any run


@dataclass(frozen=True)
class Repeat:
    """How much of the error repeats, and for how long."""

    share: np.ndarray  # part of the variance that is kept (3,)
    length: np.ndarray  # metres of travel (3,)

    def decay(self, travel):
        return np.exp(-travel / self.length)


def wheel_travel(left, right):
    return (abs(left) + abs(right)) / 2.0


def fit_repeat(sequences):
    """The most likely Repeat, by a search over SHARES and LENGTHS.

    Each sequence is one marker in one run: the travel at every sighting (N,)
    and the errors divided by their predicted standard deviation (N, 3). The
    variance of the sum is kept at one, so the predicted noise is not rescaled.
    Returns the Repeat and the gain in log likelihood per detection over
    independent errors (3,).
    """
    share = SHARES[:, None, None]
    total = np.zeros((len(SHARES), len(LENGTHS), 3))
    count = 0
    for travel, errors in sequences:
        mean, variance, before = 0.0, 1.0, travel[0]
        for now, error in zip(travel, errors, strict=True):
            keep = np.exp(-(now - before) / LENGTHS)[None, :, None]
            before = now
            mean, variance = keep * mean, 1.0 + keep**2 * (variance - 1.0)
            s = share * variance + 1.0 - share
            innovation = error - np.sqrt(share) * mean
            total -= 0.5 * (np.log(s) + innovation**2 / s)
            gain = np.sqrt(share) * variance / s
            mean = mean + gain * innovation
            variance = variance - gain**2 * s
        count += len(errors)
    flat = total.reshape(-1, 3)
    i, j = np.unravel_index(flat.argmax(axis=0), total.shape[:2])
    gains = (flat.max(axis=0) - total[0, 0]) / count
    return Repeat(SHARES[i], LENGTHS[j]), gains


class RepeatFilter:
    """Kalman filter with one kept error per marker and component.

    The state is the pose followed by three kept errors per marker, each with
    variance one before any measurement. With estimate=False the kept errors
    only widen the covariance and are never corrected (Schmidt filter).
    """

    def __init__(
        self,
        pose,
        covariance,
        wheel_base,
        wheel_variance,
        camera_offset,
        markers,
        repeat,
        estimate=True,
    ):
        size = 3 + 3 * len(markers)
        self.state = np.zeros(size)
        self.state[:3] = pose
        self.full = np.eye(size)
        self.full[:3, :3] = covariance
        self.wheel_base = wheel_base
        self.wheel_variance = wheel_variance
        self.camera_offset = camera_offset
        self.rows = {m.id: slice(3 + 3 * i, 6 + 3 * i) for i, m in enumerate(markers)}
        self.repeat = repeat
        self.estimate = estimate

    @property
    def pose(self):
        return self.state[:3].copy()

    @property
    def covariance(self):
        return self.full[:3, :3].copy()

    def predict(self, left, right):
        """Move the pose and let the kept errors fade."""
        f, g = motion_jacobians(self.state[:3], left, right, self.wheel_base)
        q = np.diag(self.wheel_variance * np.abs([left, right]))
        n_markers = len(self.rows)
        keep = np.tile(self.repeat.decay(wheel_travel(left, right)), n_markers)
        full = self.full
        self.state[:3] = motion(self.state[:3], left, right, self.wheel_base)
        self.state[3:] *= keep
        full[:3, :3] = f @ full[:3, :3] @ f.T + g @ q @ g.T
        full[:3, 3:] = f @ full[:3, 3:] * keep
        full[3:, :3] = full[:3, 3:].T
        full[3:, 3:] *= keep[:, None] * keep
        full[range(3, len(full)), range(3, len(full))] += 1.0 - keep**2

    def update(self, z, marker, noise, gate=None):
        """Like KalmanFilter.update; noise is diagonal and holds both parts."""
        rows = self.rows[marker.id]
        h = measurement_jacobian(self.state[:3], marker, self.camera_offset)
        variance = np.diag(noise)
        kept = np.sqrt(self.repeat.share * variance)
        innovation = z - measure(self.state[:3], marker, self.camera_offset)
        innovation = innovation - kept * self.state[rows]
        innovation[1:] = wrap(innovation[1:])
        cross = h @ self.full[:3] + kept[:, None] * self.full[rows]  # H P
        s = cross[:, :3] @ h.T + cross[:, rows] * kept
        s = s + np.diag((1.0 - self.repeat.share) * variance)
        if gate is not None and innovation @ np.linalg.solve(s, innovation) > gate:
            return False
        gain = np.linalg.solve(s, cross).T
        if not self.estimate:
            gain[3:] = 0.0
        self.state = self.state + gain @ innovation
        self.state[2] = wrap(self.state[2])
        change = gain @ cross
        full = self.full - change - change.T + gain @ s @ gain.T
        self.full = (full + full.T) / 2.0
        return True


class CountFilter(KalmanFilter):
    """Raises the noise by the number of recent sightings of the marker.

    The kept part of the variance is multiplied by 1 + 2 (sum of the
    correlations with earlier sightings), which for many equally spaced
    sightings is the variance of their mean times their number.
    """

    def __init__(self, *args, repeat):
        super().__init__(*args)
        self.repeat = repeat
        self.recent = {}  # marker id -> sum of the correlations (3,)

    def predict(self, left, right):
        super().predict(left, right)
        keep = self.repeat.decay(wheel_travel(left, right))
        self.recent = {i: n * keep for i, n in self.recent.items()}

    def update(self, z, marker, noise, gate=None):
        recent = self.recent.get(marker.id, np.zeros(3))
        raised = noise * (1.0 + 2.0 * self.repeat.share * recent)
        used = super().update(z, marker, raised, gate)
        if used:
            self.recent[marker.id] = recent + 1.0
        return used


class SpacedFilter(KalmanFilter):
    """Uses a marker again only after the wheels travelled some distance."""

    def __init__(self, *args, spacing):
        super().__init__(*args)
        self.spacing = spacing
        self.travel = 0.0
        self.last = {}  # marker id -> travel at its last use

    def predict(self, left, right):
        super().predict(left, right)
        self.travel += wheel_travel(left, right)

    def update(self, z, marker, noise, gate=None):
        if self.travel - self.last.get(marker.id, -np.inf) < self.spacing:
            return False
        used = super().update(z, marker, noise, gate)
        if used:
            self.last[marker.id] = self.travel
        return used


class IntersectionFilter(KalmanFilter):
    """Covariance intersection: safe for any correlation with the estimate.

    The estimate gets the weight w and the measurement 1 - w; w is the one that
    leaves the smallest determinant of the covariance.
    """

    WEIGHTS = np.linspace(0.02, 1.0, 50)

    def update(self, z, marker, noise, gate=None):
        h = measurement_jacobian(self.pose, marker, self.camera_offset)
        prior = np.linalg.inv(self.covariance)
        new = h.T @ (h / np.diag(noise)[:, None])
        w = self.WEIGHTS[:, None, None]
        best = self.WEIGHTS[np.argmax(np.linalg.det(w * prior + (1.0 - w) * new))]
        if gate is not None:
            innovation = z - measure(self.pose, marker, self.camera_offset)
            innovation[1:] = wrap(innovation[1:])
            s = h @ self.covariance @ h.T + noise
            if innovation @ np.linalg.solve(s, innovation) > gate:
                return False
        if best == 1.0:
            return True
        self.covariance = self.covariance / best
        return super().update(z, marker, noise / (1.0 - best))


class ScaledFilter(KalmanFilter):
    """Baseline: all predicted variances times one factor."""

    def __init__(self, *args, factor):
        super().__init__(*args)
        self.factor = factor

    def update(self, z, marker, noise, gate=None):
        return super().update(z, marker, noise * self.factor, gate)
