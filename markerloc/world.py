"""A rectangular room with square markers on its walls."""

from dataclasses import dataclass

import numpy as np

MARKER_SIZE = 0.20  # side of the black square in metres
QUIET_ZONE = 1.0 / 6.0  # white margin on each side, as a share of the side


@dataclass(frozen=True)
class Marker:
    """A vertical marker. yaw is the direction its front faces."""

    id: int
    x: float
    y: float
    z: float
    yaw: float
    size: float = MARKER_SIZE

    def corners(self, margin=0.0):
        """World corners (4, 3): top left, top right, bottom right, bottom left.

        This is the order OpenCV uses. margin widens the square on each side,
        as a share of the side.
        """
        half = self.size * (0.5 + margin)
        right = np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        centre = np.array([self.x, self.y, self.z])
        signs = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
        return np.array([centre + half * (a * right + b * up) for a, b in signs])


@dataclass(frozen=True)
class Room:
    """Walls at x = 0, x = width, y = 0 and y = depth."""

    width: float
    depth: float
    markers: tuple
    wall_height: float = 2.0
    texture_seed: int = 0


def random_room(rng, n_markers=16):
    """A room of random size with markers spread over the four walls."""
    width, depth = rng.uniform(4.0, 6.0), rng.uniform(3.5, 5.0)
    markers = []
    for i in range(n_markers):
        wall = i % 4
        along = width if wall < 2 else depth
        slots = (n_markers + 3 - wall) // 4
        # One marker per equal slot of the wall, so that they never overlap.
        lo = 0.3 + (along - 0.6) * (i // 4) / slots
        hi = 0.3 + (along - 0.6) * (i // 4 + 1) / slots
        pos = rng.uniform(lo + 0.15, hi - 0.15)
        x, y, yaw = [
            (pos, 0.0, np.pi / 2),
            (pos, depth, -np.pi / 2),
            (0.0, pos, 0.0),
            (width, pos, np.pi),
        ][wall]
        z = rng.uniform(0.2, 0.5)
        markers.append(Marker(i, float(x), float(y), float(z), float(yaw)))
    seed = int(rng.integers(2**31))
    return Room(float(width), float(depth), tuple(markers), texture_seed=seed)
