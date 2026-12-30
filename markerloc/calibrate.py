"""A filter that estimates the camera calibration while it drives.

Two numbers can be wrong: the focal length, as the logarithm of the true one
over the assumed one, and the principal point, as its horizontal shift in pixels
over the assumed focal length. Both are constant states next to the pose.

A camera with these errors sees a point that is `ahead` metres in front of it
and `left` metres to the left as if it were at ahead / scale and
left - shift * ahead / scale.

The relative heading follows the shift part of that map only. The pose solver
fits a rigid square, and the heading it finds does not change on average with a
wrong focal length (checked against rendered images in the tests).
"""

import numpy as np

from .ekf import measure, measurement_jacobian, motion_jacobians
from .geometry import wrap
from .robot import motion


def distort(z, log_scale, shift):
    """What the detector measures when the true measurement is z.

    Returns the measurement and its derivatives by z (3x3) and by
    (log_scale, shift) (3x2).
    """
    r, bearing, heading = z
    k = np.exp(log_scale)
    ahead = r * np.cos(bearing) / k
    left = r * np.sin(bearing) - shift * ahead
    squared = ahead**2 + left**2
    # Of (ahead, left) by (range, bearing, log_scale, shift).
    d_ahead = np.array([ahead / r, -r * np.sin(bearing) / k, -ahead, 0.0])
    d_left = np.array([np.sin(bearing), r * np.cos(bearing), 0.0, -ahead])
    d_left -= shift * d_ahead
    d_range = (ahead * d_ahead + left * d_left) / np.sqrt(squared)
    d_bearing = (ahead * d_left - left * d_ahead) / squared

    a = np.sin(heading)
    b = np.cos(heading) + shift * np.sin(heading)
    # Of (a, b) by (heading, log_scale, shift).
    d_a = np.array([np.cos(heading), 0.0, 0.0])
    d_b = np.array([-np.sin(heading) + shift * np.cos(heading), 0.0, a])
    d_heading = (b * d_a - a * d_b) / (a**2 + b**2)

    seen = np.array([np.sqrt(squared), np.arctan2(left, ahead), np.arctan2(a, b)])
    by_z = np.array(
        [
            [d_range[0], d_range[1], 0.0],
            [d_bearing[0], d_bearing[1], 0.0],
            [0.0, 0.0, d_heading[0]],
        ]
    )
    by_camera = np.array([d_range[2:], d_bearing[2:], d_heading[1:]])
    return seen, by_z, by_camera


class CalibrationFilter:
    """Kalman filter on (x, y, heading, log focal scale, principal point shift).

    focal_std and centre_std are the uncertainty of the calibration before the
    run. With zero the number is not estimated, and with both zero this is the
    plain filter.
    """

    def __init__(
        self,
        pose,
        covariance,
        wheel_base,
        wheel_variance,
        camera_offset,
        focal_std=0.0,
        centre_std=0.0,
    ):
        self.state = np.zeros(5)
        self.state[:3] = pose
        self.full = np.diag([0.0, 0.0, 0.0, focal_std**2, centre_std**2])
        self.full[:3, :3] = covariance
        self.wheel_base = wheel_base
        self.wheel_variance = wheel_variance
        self.camera_offset = camera_offset

    @property
    def pose(self):
        return self.state[:3].copy()

    @property
    def covariance(self):
        return self.full[:3, :3].copy()

    def predict(self, left, right):
        f, g = motion_jacobians(self.state[:3], left, right, self.wheel_base)
        q = np.diag(self.wheel_variance * np.abs([left, right]))
        full = self.full
        self.state[:3] = motion(self.state[:3], left, right, self.wheel_base)
        full[:3, :3] = f @ full[:3, :3] @ f.T + g @ q @ g.T
        full[:3, 3:] = f @ full[:3, 3:]
        full[3:, :3] = full[:3, 3:].T

    def update(self, z, marker, noise, gate=None):
        """Like KalmanFilter.update."""
        expected = measure(self.state[:3], marker, self.camera_offset)
        seen, by_z, by_camera = distort(expected, *self.state[3:])
        by_pose = by_z @ measurement_jacobian(
            self.state[:3], marker, self.camera_offset
        )
        h = np.hstack([by_pose, by_camera])
        innovation = z - seen
        innovation[1:] = wrap(innovation[1:])
        s = h @ self.full @ h.T + noise
        if gate is not None and innovation @ np.linalg.solve(s, innovation) > gate:
            return False
        gain = np.linalg.solve(s, h @ self.full).T
        self.state = self.state + gain @ innovation
        self.state[2] = wrap(self.state[2])
        keep = np.eye(5) - gain @ h
        full = keep @ self.full @ keep.T + gain @ noise @ gain.T
        # Without this, rounding builds up while the robot stands still.
        self.full = (full + full.T) / 2.0
        return True
