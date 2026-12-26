"""Draw what the robot's camera sees, with blur, darkness, noise and occlusion."""

from dataclasses import dataclass

import cv2
import numpy as np

from .world import QUIET_ZONE

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CELL_PX = 16  # texture pixels per marker cell; 6 cells make the black square
SUPERSAMPLE = 3


@dataclass(frozen=True)
class Condition:
    """How the images are degraded."""

    exposure: float = 0.01  # seconds; with the turning speed it sets the blur
    light: float = 1.0  # 1 is normal, smaller is darker
    noise: float = 2.0  # standard deviation of the sensor noise in grey levels
    occlusion: float = 0.0  # probability that a marker is partly covered


def marker_texture(marker_id):
    """The marker with its white margin, as an 8-bit image."""
    side = 6 * CELL_PX
    # OpenCV before 4.7, as shipped with Ubuntu 24.04, has another name for this.
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    image = draw(DICTIONARY, marker_id, side)
    return cv2.copyMakeBorder(
        image, CELL_PX, CELL_PX, CELL_PX, CELL_PX, cv2.BORDER_CONSTANT, value=255
    )


def render_background(room, camera, pose):
    """Ray cast floor, ceiling and walls, each with a blotchy grey texture."""
    rotation, translation = camera.extrinsics(pose)
    centre = -rotation.T @ translation
    u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
    pixels = np.stack([u, v, np.ones_like(u)], axis=-1).astype(np.float32)
    rays = pixels @ (rotation.T @ np.linalg.inv(camera.matrix)).T.astype(np.float32)

    size = np.array([room.width, room.depth, room.wall_height], dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ahead = np.where(rays > 0, size - centre.astype(np.float32), -centre)
        distance = np.abs(ahead / rays)
    axis = np.argmin(distance, axis=-1)
    nearest = np.take_along_axis(distance, axis[..., None], axis=-1)
    hit = centre.astype(np.float32) + nearest * rays
    positive = np.take_along_axis(rays, axis[..., None], axis=-1)[..., 0] > 0
    face = 2 * axis + positive  # 0, 1: x walls; 2, 3: y walls; 4 floor; 5 ceiling

    # Texture coordinates are the two axes that lie in the surface.
    first = np.where(axis == 0, hit[..., 1], hit[..., 0])
    second = np.where(axis == 2, hit[..., 1], hit[..., 2])
    rng = np.random.default_rng(room.texture_seed)
    # Padded by wrapping around, so that the texture repeats without a seam.
    blotches = np.pad(rng.uniform(-22, 22, (32, 32)), 2, mode="wrap")
    texture = cv2.resize(
        blotches.astype(np.float32), (288, 288), interpolation=cv2.INTER_CUBIC
    )[16:-16, 16:-16]
    column = (first * 40).astype(int) % 256
    row = (second * 40 + face * 41).astype(int) % 256
    shade = np.array([150, 135, 165, 120, 85, 190], dtype=np.float32)
    return shade[face] + texture[row, column]


def draw_marker(image, marker, camera, pose):
    """Paste one marker into the image, if its front is in view."""
    corners = marker.corners(margin=QUIET_ZONE)
    pixels, depth = camera.project(corners, pose)
    rotation, translation = camera.extrinsics(pose)
    centre = -rotation.T @ translation
    normal = np.array([np.cos(marker.yaw), np.sin(marker.yaw)])
    facing = normal @ (centre[:2] - np.array([marker.x, marker.y])) > 0
    if not facing or np.any(depth < 0.05):
        return
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(
        np.ceil(pixels.max(axis=0)).astype(int) + 2, [camera.width, camera.height]
    )
    if x1 <= x0 or y1 <= y0:
        return

    # Warp into a finer grid and average down, so that small markers stay clean.
    # Fine pixel s covers image coordinate (s + 0.5) / k - 0.5.
    texture = marker_texture(marker.id)
    n = texture.shape[0]
    source = np.float32([[0, 0], [n, 0], [n, n], [0, n]]) - 0.5
    k = SUPERSAMPLE
    target = (pixels - [x0, y0] + 0.5) * k - 0.5
    homography = cv2.getPerspectiveTransform(source, np.float32(target))
    size = (int(x1 - x0), int(y1 - y0))
    fine = (size[0] * k, size[1] * k)
    paint = cv2.warpPerspective(
        texture.astype(np.float32),
        homography,
        fine,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mask = np.zeros((fine[1], fine[0]), np.float32)
    cv2.fillConvexPoly(mask, np.int32(np.round(target * 16)), 1.0, cv2.LINE_8, 4)
    paint = cv2.resize(paint * mask, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    # White card printed at 235, black at 30.
    paint = 30.0 * alpha + paint * (205.0 / 255.0)
    patch = image[y0:y1, x0:x1]
    image[y0:y1, x0:x1] = patch * (1.0 - alpha) + paint


def occlude(image, marker, camera, pose, rng):
    """Cover part of one marker with a grey disc at a random spot on its edge."""
    pixels, depth = camera.project(marker.corners(), pose)
    if np.any(depth < 0.05):
        return
    i = rng.integers(4)
    point = pixels[i] + rng.uniform() * (pixels[(i + 1) % 4] - pixels[i])
    side = np.linalg.norm(pixels - np.roll(pixels, 1, axis=0), axis=1).mean()
    radius = side * rng.uniform(0.08, 0.25)
    if np.all(np.abs(point) < 1e4):
        cv2.circle(
            image,
            (int(point[0]), int(point[1])),
            max(1, int(radius)),
            float(rng.uniform(60, 180)),
            -1,
        )


def motion_blur(image, camera, turn_rate, exposure):
    """Average the views the camera sweeps over while turning during the exposure.

    The blur from driving forward is much smaller and is left out.
    """
    swept = turn_rate * exposure
    shift = camera.focal * abs(swept)
    if shift < 0.5:
        return image
    steps = min(int(np.ceil(shift)) + 1, 25)
    k = camera.matrix
    total = np.zeros_like(image)
    for angle in np.linspace(-swept / 2, swept / 2, steps):
        c, s = np.cos(angle), np.sin(angle)
        # Turning left about the vertical axis moves the scene to the right.
        rotation = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        homography = k @ rotation @ np.linalg.inv(k)
        total += cv2.warpPerspective(
            image,
            homography,
            (camera.width, camera.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return total / steps


def render(room, camera, pose, condition, rng, turn_rate=0.0):
    """One 8-bit grey image seen from a robot pose."""
    image = render_background(room, camera, pose)
    for marker in room.markers:
        draw_marker(image, marker, camera, pose)
        if rng.uniform() < condition.occlusion:
            occlude(image, marker, camera, pose, rng)
    image = motion_blur(image, camera, turn_rate, condition.exposure)
    image = cv2.GaussianBlur(image, (0, 0), 0.6)  # the lens
    image = image * condition.light
    image = image + rng.normal(0.0, condition.noise, image.shape)
    return np.clip(np.round(image), 0, 255).astype(np.uint8)
