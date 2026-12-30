from dataclasses import replace

import numpy as np

from markerloc.calibrate import CalibrationFilter, distort
from markerloc.detector import detect
from markerloc.ekf import KalmanFilter, measure
from markerloc.geometry import Camera, wrap
from markerloc.render import Condition
from markerloc.simulate import camera_image, make_world, metrics, record, run_filter
from markerloc.world import Marker


def test_distortion_jacobians_against_finite_differences():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform([0.3, -0.6, 2.0, -0.2, -0.05], [5.0, 0.6, 4.3, 0.2, 0.05])
        _, by_z, by_camera = distort(x[:3], *x[3:])
        numeric = np.zeros((3, 5))
        for i in range(5):
            step = np.eye(5)[i] * 1e-6
            high, low = x + step, x - step
            difference = distort(high[:3], *high[3:])[0] - distort(low[:3], *low[3:])[0]
            difference[1:] = wrap(difference[1:])
            numeric[:, i] = difference / 2e-6
        np.testing.assert_allclose(np.hstack([by_z, by_camera]), numeric, atol=1e-6)


def test_distortion_predicts_what_the_detector_measures():
    assumed = Camera()
    true = replace(assumed, focal=1.05 * assumed.focal, centre_shift=10.0)
    log_scale, shift = np.log(1.05), 10.0 / assumed.focal
    plain, modelled = [], []
    for seed in range(2):
        world = make_world(seed, 20)
        markers = {m.id: m for m in world.room.markers}
        for step in list(world.image_seeds)[::4]:
            image = camera_image(world, step, Condition(), true)
            for d in detect(image, assumed, set(markers)):
                z = measure(world.poses[step], markers[d.id], assumed.offset)
                plain.append(wrap(d.z - z)[1])
                modelled.append(wrap(d.z - distort(z, log_scale, shift)[0])[1])
    assert len(plain) > 50
    assert np.median(np.abs(modelled)) < 0.0005
    assert np.median(np.abs(plain)) > 0.01


def test_without_calibration_states_it_is_the_plain_filter():
    run = record(3, duration=10)

    def noise(detection):
        return np.diag([0.05, 0.002, 0.07]) ** 2

    a = run_filter(run, noise)
    b = run_filter(run, noise, make=CalibrationFilter)
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    np.testing.assert_allclose(a[1], b[1], atol=1e-12)


def test_a_wrong_focal_length_and_centre_are_found():
    assumed = Camera()
    true = replace(assumed, focal=1.05 * assumed.focal, centre_shift=10.0)
    run = record(5, duration=20, camera=assumed, true_camera=true)

    def noise(detection):
        return np.diag([0.05, 0.001, 0.07]) ** 2

    filters = []

    def make(*args):
        filters.append(CalibrationFilter(*args, focal_std=0.03, centre_std=0.02))
        return filters[-1]

    calibrated = metrics(run, *run_filter(run, noise, make=make))
    plain = metrics(run, *run_filter(run, noise, make=KalmanFilter))
    assert abs(filters[0].state[3] - np.log(1.05)) < 0.01
    assert abs(filters[0].state[4] - 0.02) < 0.005
    assert calibrated["position_rmse_m"] < 0.5 * plain["position_rmse_m"]


def test_covariance_stays_valid_while_standing_still():
    # One marker to the side: nothing separates the focal scale from the range.
    marker = Marker(0, 3.76, 1.37, 0.3, 0.35 - np.pi)
    noise_std = np.array([0.02, 0.0005, 0.05])
    rng = np.random.default_rng(48)
    kalman = CalibrationFilter(
        np.zeros(3), np.eye(3) * 0.05**2, 0.3, 4e-4, 0.1, focal_std=0.03
    )
    for _ in range(600):
        kalman.predict(0.0, 0.0)
        z = measure(np.array([0.05, -0.08, 0.02]), marker, 0.1)
        kalman.update(z + rng.normal(0.0, noise_std), marker, np.diag(noise_std**2))
        np.testing.assert_array_equal(kalman.full, kalman.full.T)
        assert np.linalg.eigvalsh(kalman.full)[0] > -1e-12
    assert np.hypot(*kalman.pose[:2]) < 0.5


def test_a_wrong_focal_length_leaves_the_solved_heading():
    assumed = Camera()
    true = replace(assumed, focal=1.05 * assumed.focal)
    signed = []
    for seed in range(4):
        world = make_world(seed, 20)
        markers = {m.id: m for m in world.room.markers}
        for step in list(world.image_seeds)[::4]:
            image = camera_image(world, step, Condition(), true)
            for d in detect(image, assumed, set(markers)):
                z = measure(world.poses[step], markers[d.id], assumed.offset)
                modelled = distort(z, np.log(1.05), 0.0)[0]
                signed.append(wrap(d.z - modelled)[2] * np.sign(np.sin(z[2])))
    assert len(signed) > 100
    assert abs(np.median(signed)) < 0.008
