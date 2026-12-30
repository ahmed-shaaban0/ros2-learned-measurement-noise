"""Angles, the camera model and the frames of robot, camera and markers.

World: x and y on the floor, z up. Camera: x right, y down, z forward.
A robot pose is (x, y, heading). The camera is level and looks forward.
"""

from dataclasses import dataclass

import numpy as np


def wrap(angle):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class Camera:
    """Pinhole camera mounted on the robot, without lens distortion."""

    width: int = 640
    height: int = 480
    focal: float = 500.0
    offset: float = 0.10  # metres in front of the robot centre
    mount_height: float = 0.30  # metres above the floor
    centre_shift: float = 0.0  # principal point right of the middle, pixels

    @property
    def matrix(self):
        """The 3x3 intrinsic matrix. Pixel centres are at integer coordinates."""
        return np.array(
            [
                [self.focal, 0.0, (self.width - 1) / 2.0 + self.centre_shift],
                [0.0, self.focal, (self.height - 1) / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )

    def extrinsics(self, pose):
        """Rotation and translation that take world points into the camera frame."""
        x, y, heading = pose
        c, s = np.cos(heading), np.sin(heading)
        rotation = np.array([[s, -c, 0.0], [0.0, 0.0, -1.0], [c, s, 0.0]])
        centre = np.array([x + self.offset * c, y + self.offset * s, self.mount_height])
        return rotation, -rotation @ centre

    def project(self, points, pose):
        """Project world points (N, 3). Return pixels (N, 2) and depths (N,)."""
        rotation, translation = self.extrinsics(pose)
        in_camera = points @ rotation.T + translation
        pixels = in_camera @ self.matrix.T
        return pixels[:, :2] / pixels[:, 2:], in_camera[:, 2]
