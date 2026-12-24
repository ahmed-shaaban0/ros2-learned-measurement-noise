"""Extended Kalman filter on (x, y, heading) with wheel odometry and markers.

A marker measurement is (range, bearing, relative heading): the distance and
direction of the marker centre seen from the camera, and the direction the
marker faces, both angles relative to the robot's heading.
"""

import numpy as np

from .geometry import wrap
from .robot import motion


def motion_jacobians(pose, left, right, wheel_base):
    """Derivatives of the motion by the pose (3x3) and the wheel distances (3x2)."""
    distance = (left + right) / 2.0
    middle = pose[2] + (right - left) / wheel_base / 2.0
    c, s = np.cos(middle), np.sin(middle)
    by_pose = np.array([[1, 0, -distance * s], [0, 1, distance * c], [0, 0, 1]])
    by_distance_turn = np.array([[c, -distance * s / 2], [s, distance * c / 2], [0, 1]])
    by_wheels = np.array([[0.5, 0.5], [-1 / wheel_base, 1 / wheel_base]])
    return by_pose, by_distance_turn @ by_wheels


def measure(pose, marker, camera_offset):
    """The measurement expected from a pose."""
    x, y, heading = pose
    dx = marker.x - (x + camera_offset * np.cos(heading))
    dy = marker.y - (y + camera_offset * np.sin(heading))
    return np.array(
        [
            np.hypot(dx, dy),
            wrap(np.arctan2(dy, dx) - heading),
            wrap(marker.yaw - heading),
        ]
    )


def measurement_jacobian(pose, marker, camera_offset):
    """Derivative of measure() by the pose (3x3)."""
    x, y, heading = pose
    c, s = np.cos(heading), np.sin(heading)
    dx = marker.x - (x + camera_offset * c)
    dy = marker.y - (y + camera_offset * s)
    r = np.hypot(dx, dy)
    return np.array(
        [
            [-dx / r, -dy / r, camera_offset * (dx * s - dy * c) / r],
            [dy / r**2, -dx / r**2, -camera_offset * (dx * c + dy * s) / r**2 - 1],
            [0.0, 0.0, -1.0],
        ]
    )


class KalmanFilter:
    """Pose estimate and its covariance."""

    def __init__(self, pose, covariance, wheel_base, wheel_variance, camera_offset):
        self.pose = np.array(pose, dtype=float)
        self.covariance = np.array(covariance, dtype=float)
        self.wheel_base = wheel_base
        self.wheel_variance = wheel_variance  # m^2 per metre of wheel travel
        self.camera_offset = camera_offset

    def predict(self, left, right):
        """Move the estimate by one odometry reading."""
        f, g = motion_jacobians(self.pose, left, right, self.wheel_base)
        q = np.diag(self.wheel_variance * np.abs([left, right]))
        self.pose = motion(self.pose, left, right, self.wheel_base)
        self.covariance = f @ self.covariance @ f.T + g @ q @ g.T

    def update(self, z, marker, noise, gate=None):
        """Correct the estimate with one marker measurement.

        noise is the 3x3 measurement covariance. With a gate, a measurement whose
        squared Mahalanobis distance is larger is rejected. Returns True if used.
        """
        h = measurement_jacobian(self.pose, marker, self.camera_offset)
        innovation = z - measure(self.pose, marker, self.camera_offset)
        innovation[1:] = wrap(innovation[1:])
        s = h @ self.covariance @ h.T + noise
        if gate is not None and innovation @ np.linalg.solve(s, innovation) > gate:
            return False
        gain = np.linalg.solve(s, h @ self.covariance).T
        self.pose = self.pose + gain @ innovation
        self.pose[2] = wrap(self.pose[2])
        # Joseph form keeps the covariance symmetric and positive.
        keep = np.eye(3) - gain @ h
        self.covariance = keep @ self.covariance @ keep.T + gain @ noise @ gain.T
        return True
