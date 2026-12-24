"""Differential-drive robot, its wheel odometry and random routes."""

from dataclasses import dataclass

import numpy as np

from .geometry import wrap

DT = 0.05  # seconds between odometry readings


@dataclass(frozen=True)
class Odometry:
    """How the wheel readings differ from the distance really travelled."""

    wheel_base: float = 0.30
    variance: float = 2e-4  # white noise, m^2 per metre of wheel travel
    scale_std: float = 0.01  # wheel radius error, fixed during a run
    slip_probability: float = 0.02  # chance per reading that a wheel slips
    slip_max: float = 1.0  # extra distance of a slip, as a share of the reading

    def read(self, wheels, rng):
        """Noisy readings for true wheel distances (N, 2)."""
        scale = 1.0 + rng.normal(0.0, self.scale_std, 2)
        noise = rng.normal(0.0, 1.0, wheels.shape) * np.sqrt(
            self.variance * np.abs(wheels)
        )
        slips = rng.uniform(size=wheels.shape) < self.slip_probability
        extra = slips * rng.uniform(0.0, self.slip_max, wheels.shape)
        return wheels * scale * (1.0 + extra) + noise


def motion(pose, left, right, wheel_base):
    """Pose after the left and right wheels travelled the given distances."""
    x, y, heading = pose
    distance = (left + right) / 2.0
    turn = (right - left) / wheel_base
    middle = heading + turn / 2.0
    return np.array(
        [
            x + distance * np.cos(middle),
            y + distance * np.sin(middle),
            wrap(heading + turn),
        ]
    )


def drive(room, rng, duration, odometry, speed=0.3, max_turn_rate=1.5, margin=0.6):
    """Drive between random points of the room.

    Returns the true poses (N + 1, 3) and the true wheel distances (N, 2).
    """

    def random_point():
        return rng.uniform([margin, margin], [room.width - margin, room.depth - margin])

    pose = np.array([*random_point(), rng.uniform(-np.pi, np.pi)])
    goal = random_point()
    poses, wheels = [pose], []
    for _ in range(int(round(duration / DT))):
        while np.hypot(*(goal - pose[:2])) < 0.3:
            goal = random_point()
        error = wrap(np.arctan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2])
        turn_rate = np.clip(2.0 * error, -max_turn_rate, max_turn_rate)
        forward = speed * max(0.0, np.cos(error))
        half = turn_rate * odometry.wheel_base / 2.0
        left, right = (forward - half) * DT, (forward + half) * DT
        pose = motion(pose, left, right, odometry.wheel_base)
        poses.append(pose)
        wheels.append((left, right))
    return np.array(poses), np.array(wheels)
