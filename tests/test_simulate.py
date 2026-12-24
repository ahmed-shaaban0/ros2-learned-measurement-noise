import numpy as np
import pytest

from markerloc.noise import FixedNoise
from markerloc.simulate import detection_errors, metrics, record, run_filter

NOISE = FixedNoise(0.10, 0.02, 0.15)


@pytest.fixture(scope="module")
def recording():
    return record(seed=4, duration=20.0)


def test_same_seed_gives_the_same_run(recording):
    again = record(seed=4, duration=20.0)
    assert np.array_equal(again.poses, recording.poses)
    assert np.array_equal(again.readings, recording.readings)
    assert np.array_equal(detection_errors(again), detection_errors(recording))


def test_most_detections_are_accurate(recording):
    errors = np.abs(detection_errors(recording))
    assert len(errors) > 100
    assert np.all(np.median(errors, axis=0) < [0.05, 0.01, 0.15])


def test_markers_reduce_the_position_error(recording):
    odometry = metrics(recording, *run_filter(recording))
    filtered = metrics(recording, *run_filter(recording, NOISE))
    assert filtered["position_rmse_m"] < 0.1
    assert filtered["position_rmse_m"] < odometry["position_rmse_m"]
    assert not filtered["lost"]
