from dataclasses import replace

import numpy as np
import pytest

from markerloc.adapt import (
    InnovationFilter,
    ResidualFilter,
    VariationalFilter,
)
from markerloc.ekf import measure
from markerloc.geometry import wrap
from markerloc.simulate import FILTER_WHEEL_VARIANCE, record, run_filter

STD = np.array([0.03, 0.002, 0.05])


def as_modelled(run, factors, seed=1):
    """The run as the filter assumes it: its wheel noise, and independent
    measurement errors of variance factors * STD**2."""
    rng = np.random.default_rng(seed)
    step = np.diff(run.poses, axis=0)
    middle = run.poses[:-1, 2] + wrap(step[:, 2]) / 2.0
    distance = step[:, 0] * np.cos(middle) + step[:, 1] * np.sin(middle)
    half = wrap(step[:, 2]) * run.wheel_base / 2.0
    wheels = np.stack([distance - half, distance + half], axis=1)
    spread = np.sqrt(FILTER_WHEEL_VARIANCE * np.abs(wheels))
    readings = wheels + rng.normal(0.0, spread)
    markers = {m.id: m for m in run.room.markers}
    frames = {
        step: [
            replace(
                d,
                z=measure(run.poses[step], markers[d.id], run.camera.offset)
                + rng.normal(0.0, STD * np.sqrt(factors)),
            )
            for d in frame
        ]
        for step, frame in run.frames.items()
    }
    return replace(run, frames=frames, readings=readings)


@pytest.fixture(scope="module")
def run():
    return record(7, duration=60)


def scale_after(run, factors, kind, **settings):
    filters = []

    def make(*args):
        assert args[3] == FILTER_WHEEL_VARIANCE
        filters.append(kind(*args, **settings))
        return filters[-1]

    run_filter(as_modelled(run, factors), lambda d: np.diag(STD**2), make=make)
    return filters[0].scale


@pytest.mark.parametrize(
    "kind, settings",
    [(VariationalFilter, {"forget": 0.995}), (ResidualFilter, {"window": 200})],
)
def test_a_known_factor_is_recovered(run, kind, settings):
    factors = np.array([4.0, 1.0, 0.5])
    scale = scale_after(run, factors, kind, **settings)
    np.testing.assert_allclose(scale, factors, rtol=0.35)


def test_the_innovation_estimate_recovers_range_and_heading(run):
    # Not bearing: the pose explains nearly all of that innovation, and the
    # noise is lost in the difference of two much larger numbers.
    factors = np.array([4.0, 1.0, 0.5])
    scale = scale_after(run, factors, InnovationFilter, window=200)
    np.testing.assert_allclose(scale[[0, 2]], factors[[0, 2]], rtol=0.35)


def test_factor_is_one_before_any_detection():
    args = (np.zeros(3), np.eye(3) * 0.01, 0.3, 4e-4, 0.1)
    np.testing.assert_array_equal(VariationalFilter(*args, forget=0.99).scale, 1.0)
    np.testing.assert_array_equal(InnovationFilter(*args, window=100).scale, 1.0)
