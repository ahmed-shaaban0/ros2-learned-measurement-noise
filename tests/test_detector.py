import cv2
import numpy as np

from markerloc.detector import FEATURES, detect
from markerloc.ekf import measure
from markerloc.geometry import Camera, wrap
from markerloc.render import Condition, render
from markerloc.world import Marker, Room

CAMERA = Camera()
MARKER = Marker(7, 0.0, 2.0, 0.4, 0.0)
ROOM = Room(5.0, 4.0, (MARKER,))


def shot(pose, condition=None, turn_rate=0.0):
    condition = condition or Condition(noise=0.0)
    image = render(ROOM, CAMERA, pose, condition, np.random.default_rng(0), turn_rate)
    return detect(image, CAMERA)


def test_measurement_agrees_with_the_filter_model():
    for pose in [(1.2, 2.0, np.pi), (1.5, 1.2, 2.5), (1.0, 2.6, -2.7)]:
        (detection,) = shot(pose)
        error = detection.z - measure(pose, MARKER, CAMERA.offset)
        error[1:] = wrap(error[1:])
        assert detection.id == 7
        assert abs(error[0]) < 0.03
        assert abs(error[1]) < 0.01
        assert abs(error[2]) < 0.12


def test_features_follow_distance_blur_and_light():
    pose = (1.2, 2.0, np.pi - 0.15)
    index = {name: i for i, name in enumerate(FEATURES)}
    near = shot(pose)[0].features
    far = shot((2.5, 2.0, np.pi - 0.1))[0].features
    blurred = shot(pose, Condition(noise=0.0, exposure=0.02), turn_rate=1.0)[0].features
    dark = shot(pose, Condition(noise=1.0, light=0.4))[0].features
    assert len(near) == len(FEATURES)
    assert far[index["size_px"]] < near[index["size_px"]]
    assert far[index["distance"]] > near[index["distance"]]
    assert blurred[index["sharpness"]] < near[index["sharpness"]]
    assert dark[index["contrast"]] < near[index["contrast"]]


def test_unknown_markers_are_ignored():
    image = render(ROOM, CAMERA, (1.2, 2.0, np.pi), Condition(), np.random.default_rng(0))
    assert detect(image, CAMERA, known_ids={1, 2}) == []


def test_a_nan_solution_from_the_solver_is_skipped(monkeypatch):
    real = cv2.solvePnPGeneric

    def with_nan_first(*args, **kwargs):
        ok, rvecs, tvecs, errors = real(*args, **kwargs)
        nan = np.full((3, 1), np.nan)
        return ok, (nan, rvecs[0]), (nan, tvecs[0]), errors

    monkeypatch.setattr(cv2, "solvePnPGeneric", with_nan_first)
    (detection,) = shot((1.2, 2.0, np.pi))
    assert np.all(np.isfinite(detection.z))


def test_a_marker_grouped_with_its_margin_by_default_settings_is_found():
    marker = Marker(6, 0.0, 2.039, 0.494, 0.0)
    room = Room(5.0, 4.0, (marker,))
    pose = (3.145, 3.307, -2.251)
    image = render(room, CAMERA, pose, Condition(), np.random.default_rng(0))
    assert [d.id for d in detect(image, CAMERA)] == [6]
