"""Find markers in an image and turn each one into a measurement and features."""

from dataclasses import dataclass

import cv2
import numpy as np

from .render import DICTIONARY
from .world import MARKER_SIZE

FEATURES = (
    "size_px",  # mean side length in the image
    "view_angle",  # between the marker normal and the line to the camera
    "sharpness",  # strongest gradients divided by the contrast
    "contrast",  # spread of grey levels
    "reprojection_error",  # root mean square, pixels
    "distance",  # from the camera, as solved
)


@dataclass(frozen=True)
class Detection:
    id: int
    z: np.ndarray  # range, bearing, relative heading
    features: np.ndarray  # in the order of FEATURES
    corners: np.ndarray  # pixels (4, 2)


def _parameters():
    # OpenCV before 4.7 makes the parameters with a function of another name.
    make = getattr(cv2.aruco, "DetectorParameters_create", None)
    parameters = make() if make else cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    # The default (0.125) groups the black square with the edge of its white
    # margin and then misses some sharp, well placed markers.
    parameters.minMarkerDistanceRate = 0.05
    return parameters


def _detector():
    """A function from an image to (corners, ids, rejected), old and new OpenCV."""
    parameters = _parameters()
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(DICTIONARY, parameters).detectMarkers
    return lambda image: cv2.aruco.detectMarkers(
        image, DICTIONARY, parameters=parameters
    )


FIND_MARKERS = _detector()


def solve_pose(corners, camera, size=MARKER_SIZE):
    """Marker pose in the camera frame: (rotation, translation, error in pixels).

    A square has two poses that explain its corners almost equally well. Markers
    hang vertically and the camera is level, so when the errors are close the
    solution with the more level normal is taken. Returns None if neither
    solution is a number.
    """
    half = size / 2.0
    points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]]
    )
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        points, corners, camera.matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    solutions = []
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(points, rvec, tvec, camera.matrix, None)
        error = np.sqrt(np.mean(np.sum((projected[:, 0] - corners) ** 2, axis=1)))
        rotation, _ = cv2.Rodrigues(rvec)
        solutions.append((float(error), rotation, tvec.ravel()))
    # The solver can return a solution full of NaN next to a good one.
    solutions = [s for s in solutions if np.isfinite(s[0])]
    if not solutions:
        return None
    best = min(s[0] for s in solutions)
    close = [s for s in solutions if s[0] <= 2.0 * best + 0.1]
    # The camera's y axis is vertical, so a level normal has a small y part.
    error, rotation, translation = min(close, key=lambda s: abs(s[1][1, 2]))
    return rotation, translation, error


def appearance(image, corners):
    """Sharpness and contrast of the image around a marker."""
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 3
    patch = image[y0:y1, x0:x1].astype(np.float32)
    low, high = np.percentile(patch, [5, 95])
    contrast = max(float(high - low), 1.0)
    gradient = np.hypot(
        cv2.Sobel(patch, cv2.CV_32F, 1, 0), cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    )
    # A Sobel filter returns 8 times the grey level change per pixel.
    sharpness = float(np.percentile(gradient, 90)) / 8.0 / contrast
    return sharpness, contrast


def detect(image, camera, known_ids=None, size=MARKER_SIZE):
    """All markers found in a grey image."""
    found, ids, _ = FIND_MARKERS(image)
    detections = []
    if ids is None:
        return detections
    for corners, marker_id in zip(found, ids.ravel(), strict=True):
        if known_ids is not None and marker_id not in known_ids:
            continue
        corners = corners.reshape(4, 2).astype(float)
        pose = solve_pose(corners, camera, size)
        if pose is None:
            continue
        rotation, t, error = pose
        normal = rotation[:, 2]
        distance = float(np.linalg.norm(t))
        view = float(np.arccos(np.clip(-normal @ t / distance, -1.0, 1.0)))
        # Camera axes are right, down, forward; the robot's are forward, left.
        z = np.array(
            [
                np.hypot(t[0], t[2]),
                np.arctan2(-t[0], t[2]),
                np.arctan2(-normal[0], normal[2]),
            ]
        )
        side = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).mean()
        sharpness, contrast = appearance(image, corners)
        features = np.array([side, view, sharpness, contrast, error, distance])
        detections.append(Detection(int(marker_id), z, features, corners))
    return detections
