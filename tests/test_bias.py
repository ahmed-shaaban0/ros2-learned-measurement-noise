import numpy as np
import pytest

from markerloc.bias import SIZE, correct_range, fit_missing_pixels
from markerloc.conditions import record_condition
from markerloc.geometry import wrap
from markerloc.simulate import detection_errors, flip_signs, position_nll


@pytest.fixture(scope="module")
def recording():
    return record_condition("same", 5, 8.0)


def all_detections(recording):
    return [d for frame in recording.frames.values() for d in frame]


def test_missing_pixels_are_found_in_spite_of_outliers():
    rng = np.random.default_rng(0)
    sizes, truth = rng.uniform(20, 90, 500), rng.uniform(1, 5, 500)
    ranges = truth * (1.0 + 0.4 / sizes) + rng.normal(0.0, 0.002, 500)
    ranges[:20] += 2.0
    missing = fit_missing_pixels(sizes, ranges, ranges - truth)
    assert missing == pytest.approx(0.4, abs=0.05)


def test_correction_shortens_ranges_and_leaves_the_run_alone(recording):
    before = [d.z.copy() for d in all_detections(recording)]
    corrected = correct_range(recording, 0.35)
    for old, d in zip(before, all_detections(corrected), strict=True):
        assert d.z[0] == pytest.approx(old[0] / (1 + 0.35 / d.features[SIZE]))
        assert np.array_equal(d.z[1:], old[1:])
    for old, d in zip(before, all_detections(recording), strict=True):
        assert np.array_equal(old, d.z)


def test_markers_look_too_small_and_the_correction_helps(recording):
    raw = detection_errors(recording)[:, 0]
    corrected = detection_errors(correct_range(recording, 0.36))[:, 0]
    assert np.mean(raw > 0) > 0.9
    assert np.median(np.abs(corrected)) < 0.5 * np.median(np.abs(raw))


def test_flipped_signs_keep_the_size_of_every_error(recording):
    old, new = detection_errors(recording), detection_errors(flip_signs(recording, 5))
    assert np.allclose(np.abs(wrap(old)), np.abs(wrap(new)), atol=1e-12)
    assert 0.3 < np.mean(old * new > 0) < 0.7


def test_likelihood_loss_prefers_the_right_covariance(recording):
    rng = np.random.default_rng(1)
    poses = recording.poses + rng.normal(0.0, 0.1, recording.poses.shape)
    losses = [
        position_nll(recording, poses, np.tile(np.eye(3) * s**2, (len(poses), 1, 1)))
        for s in (0.05, 0.1, 0.2)
    ]
    assert np.argmin(losses) == 1
