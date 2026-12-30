"""Filters that scale the predicted noise while they run.

The measurement covariance is the predicted one with each of the three variances
(range, bearing, relative heading) times its own factor. The factors are
estimated from the innovations of the run itself.
"""

from collections import deque

import numpy as np

from .ekf import KalmanFilter, measure, measurement_jacobian
from .geometry import wrap

MIN_SCALE = 0.1  # of a variance


class VariationalFilter(KalmanFilter):
    """Variational Bayes estimate of the factors (Särkkä and Nummenmaa, 2009).

    Each factor has an inverse gamma distribution (a, b) with the estimate b / a.
    Before every detection both are multiplied by `forget`, so that older
    detections count less.
    """

    PRIOR = 2.0  # a and b at the start: a factor of one, loosely held
    ITERATIONS = 3

    def __init__(self, *args, forget):
        super().__init__(*args)
        self.forget = forget
        self.a = np.full(3, self.PRIOR)
        self.b = np.full(3, self.PRIOR)

    @property
    def scale(self):
        return np.maximum(self.b / self.a, MIN_SCALE)

    def update(self, z, marker, noise, gate=None):
        h = measurement_jacobian(self.pose, marker, self.camera_offset)
        innovation = z - measure(self.pose, marker, self.camera_offset)
        innovation[1:] = wrap(innovation[1:])
        predicted = np.diag(noise)
        spread = h @ self.covariance @ h.T
        if gate is not None:
            s = spread + np.diag(self.scale * predicted)
            if innovation @ np.linalg.solve(s, innovation) > gate:
                return False
        a = self.forget * self.a + 0.5
        before = self.forget * self.b
        scale = self.scale
        for _ in range(self.ITERATIONS):
            r = np.diag(scale * predicted)
            gain = np.linalg.solve(spread + r, h @ self.covariance).T
            residual = innovation - h @ gain @ innovation
            keep = np.eye(3) - gain @ h
            covariance = keep @ self.covariance @ keep.T + gain @ r @ gain.T
            left = residual**2 + np.diag(h @ covariance @ h.T)
            b = before + 0.5 * left / predicted
            scale = np.maximum(b / a, MIN_SCALE)
        self.a, self.b = a, b
        return super().update(z, marker, np.diag(scale * predicted))


class InnovationFilter(KalmanFilter):
    """The classical estimate from a window of innovations (Mehra, 1970).

    The squared innovation minus the part that the pose explains is the noise
    variance; its mean over the last `window` detections, divided by the
    predicted variance, is the factor. It starts at one and uses earlier
    detections only.
    """

    START = 10  # detections before the factor leaves one

    def __init__(self, *args, window):
        super().__init__(*args)
        self.samples = deque(maxlen=window)

    @property
    def scale(self):
        if len(self.samples) < min(self.START, self.samples.maxlen):
            return np.ones(3)
        return np.maximum(np.mean(self.samples, axis=0), MIN_SCALE)

    def update(self, z, marker, noise, gate=None):
        h = measurement_jacobian(self.pose, marker, self.camera_offset)
        innovation = z - measure(self.pose, marker, self.camera_offset)
        innovation[1:] = wrap(innovation[1:])
        spread = np.diag(h @ self.covariance @ h.T)
        used = super().update(z, marker, noise * self.scale, gate)
        if used:
            self.samples.append((innovation**2 - spread) / np.diag(noise))
        return used


class ResidualFilter(InnovationFilter):
    """The window estimate from what is left after the update.

    The squared residual plus the part that the pose can still not explain has
    the noise variance as its mean, and is never negative.
    """

    def update(self, z, marker, noise, gate=None):
        used = KalmanFilter.update(self, z, marker, noise * self.scale, gate)
        if used:
            h = measurement_jacobian(self.pose, marker, self.camera_offset)
            residual = z - measure(self.pose, marker, self.camera_offset)
            residual[1:] = wrap(residual[1:])
            left = residual**2 + np.diag(h @ self.covariance @ h.T)
            self.samples.append(left / np.diag(noise))
        return used
