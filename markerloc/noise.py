"""Noise models: each one gives the 3x3 measurement covariance of a detection."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedNoise:
    """The same standard deviations for every detection."""

    range_std: float  # metres
    bearing_std: float  # radians
    heading_std: float  # radians

    def __call__(self, detection):
        return np.diag([self.range_std, self.bearing_std, self.heading_std]) ** 2
