import cv2
import numpy as np
import pytest

from markerloc.geometry import Camera, wrap
from markerloc.render import DICTIONARY, Condition, motion_blur, render
from markerloc.world import Marker, Room, random_room

CAMERA = Camera()


def test_wrap():
    assert wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert wrap(-3 * np.pi / 2) == pytest.approx(np.pi / 2)


def test_projection_matches_opencv():
    rng = np.random.default_rng(1)
    for _ in range(20):
        pose = rng.uniform([-1, -1, -np.pi], [1, 1, np.pi])
        rotation, translation = CAMERA.extrinsics(pose)
        in_camera = rng.uniform([-1, -0.5, 0.5], [1, 0.5, 4], (10, 3))
        points = (in_camera - translation) @ rotation
        ours, depth = CAMERA.project(points, pose)
        rvec, _ = cv2.Rodrigues(rotation)
        theirs, _ = cv2.projectPoints(points, rvec, translation, CAMERA.matrix, None)
        assert np.allclose(ours, theirs.reshape(-1, 2), atol=1e-6)
        assert np.allclose(depth, in_camera[:, 2])


def test_camera_axes():
    """A point ahead and to the left of the robot appears left of the centre."""
    pixels, depth = CAMERA.project(np.array([[2.0, 0.5, 0.5]]), (0.0, 0.0, 0.0))
    assert depth[0] == pytest.approx(1.9)
    assert pixels[0, 0] < CAMERA.width / 2
    assert pixels[0, 1] < CAMERA.height / 2


@pytest.mark.parametrize("pose", [(1.2, 2.0, np.pi), (2.5, 1.2, 2.6), (1.0, 2.6, -2.7)])
def test_rendered_corners_lie_where_projected(pose):
    marker = Marker(3, 0.0, 2.0, 0.35, 0.0)
    room = Room(5.0, 4.0, (marker,))
    rng = np.random.default_rng(0)
    image = render(room, CAMERA, pose, Condition(noise=0.0), rng)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, params).detectMarkers(image)
    assert ids is not None and ids.ravel().tolist() == [3]
    expected, _ = CAMERA.project(marker.corners(), pose)
    assert np.abs(corners[0][0] - expected).max() < 0.5


def test_marker_seen_from_behind_is_not_drawn():
    marker = Marker(3, 2.0, 2.0, 0.3, np.pi)  # faces -x, robot looks from +x
    empty = Room(5.0, 4.0, ())
    full = Room(5.0, 4.0, (marker,))
    images = [
        render(
            r, CAMERA, (3.5, 2.0, np.pi), Condition(noise=0.0), np.random.default_rng(0)
        )
        for r in (empty, full)
    ]
    assert np.array_equal(*images)


def test_motion_blur_widens_edges_with_turn_rate():
    image = np.zeros((CAMERA.height, CAMERA.width), np.float64)
    image[:, 320:] = 200.0

    def edge_width(blurred):
        row = blurred[240]
        return np.sum((row > 10) & (row < 190))

    slow = motion_blur(image, CAMERA, 0.2, 0.01)
    fast = motion_blur(image, CAMERA, 2.0, 0.02)
    assert edge_width(motion_blur(image, CAMERA, 0.0, 0.02)) == 0
    assert edge_width(fast) > edge_width(slow) + 10


def test_darkness_and_determinism():
    room = random_room(np.random.default_rng(2))

    def shot(light):
        return render(
            room, CAMERA, (2, 2, 0), Condition(light=light), np.random.default_rng(5)
        )

    assert np.array_equal(shot(1.0), shot(1.0))
    assert shot(0.3).mean() < 0.4 * shot(1.0).mean()


def test_random_room_markers_do_not_overlap():
    for seed in range(20):
        markers = random_room(np.random.default_rng(seed)).markers
        for i, a in enumerate(markers):
            for b in markers[i + 1 :]:
                assert np.hypot(a.x - b.x, a.y - b.y) > 0.25


def test_occlusion_covers_part_of_a_marker():
    room = Room(5.0, 4.0, (Marker(3, 0.0, 2.0, 0.35, 0.0),))
    clean, covered = [
        render(
            room,
            CAMERA,
            (1.2, 2.0, np.pi),
            Condition(noise=0.0, occlusion=share),
            np.random.default_rng(0),
        )
        for share in (0.0, 1.0)
    ]
    assert np.sum(np.abs(clean.astype(int) - covered) > 20) > 100
