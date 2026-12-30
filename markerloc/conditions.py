"""The conditions of training and testing.

A condition belongs to a run and is drawn from the run's seed, so that every
noise model sees the same images.
"""

from dataclasses import replace

import numpy as np

from .geometry import Camera
from .render import Condition
from .robot import DT
from .simulate import record

TEST_CONDITIONS = ("same", "blur", "dark", "occlusion", "focal", "mix")
MIX_SECONDS = 10.0  # how often the mixed condition changes
FOCAL_ERROR = 1.05  # true focal length over the assumed one
CENTRE_ERROR = 10.0  # true principal point right of the assumed one, pixels


def training_like(rng):
    """Clean images with mild blur and light changes."""
    return Condition(
        exposure=rng.uniform(0.005, 0.015),
        light=rng.uniform(0.6, 1.1),
        noise=rng.uniform(1.5, 3.0),
    )


def harder(name, base):
    """One of the harder conditions, made from a training-like one."""
    changes = {
        "same": {},
        "focal": {},  # the camera changes, not the image
        "centre": {},
        "blur": {"exposure": 0.04},
        "dark": {"light": 0.15, "noise": 4.0},
        "occlusion": {"occlusion": 0.5},
    }
    return replace(base, **changes[name])


def schedule(name, seed, duration):
    """A function from the step number to the condition of a run."""
    rng = np.random.default_rng([seed, 7])
    base = training_like(rng)
    if name != "mix":
        fixed = harder(name, base)
        return lambda step: fixed
    parts = int(np.ceil(duration / MIX_SECONDS))
    order = []
    while len(order) < parts:  # each kind once before any is repeated
        order += list(rng.permutation(["same", "blur", "dark", "occlusion"]))
    return lambda step: harder(
        order[min(int((step - 1) * DT / MIX_SECONDS), parts - 1)], base
    )


def true_camera(name, camera):
    """The camera that takes the images."""
    if name == "focal":
        return replace(camera, focal=camera.focal * FOCAL_ERROR)
    if name == "centre":
        return replace(camera, centre_shift=CENTRE_ERROR)
    return camera


def record_condition(name, seed, duration=60.0):
    """A run in one of the test conditions; "same" also serves for training."""
    camera = Camera()
    return record(
        seed,
        schedule(name, seed, duration),
        duration,
        camera,
        true_camera=true_camera(name, camera),
    )
