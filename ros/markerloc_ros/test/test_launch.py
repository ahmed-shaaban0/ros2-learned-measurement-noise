"""The four nodes run together and give the estimate that the library gives."""

import json
import tempfile
import time
import unittest
from pathlib import Path

import launch_testing.actions
import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from markerloc.conditions import record_condition
from markerloc.noise import load_models
from markerloc.simulate import metrics, run_filter

SEED, DURATION, CONDITION = 20000, 12.0, "mix"
OUTPUT = Path(tempfile.mkdtemp()) / "metrics.json"


@pytest.mark.launch_test
def generate_test_description():
    share = Path(get_package_share_directory("markerloc_ros"))
    arguments = {
        "seed": str(SEED),
        "duration": str(DURATION),
        "condition": CONDITION,
        "noise_model": "learned",
        "rate": "4.0",
        "output": str(OUTPUT),
    }
    demo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share / "launch" / "demo.launch.py")),
        launch_arguments=arguments.items(),
    )
    return LaunchDescription([demo, launch_testing.actions.ReadyToTest()])


class TestDemo(unittest.TestCase):
    def test_same_estimate_as_the_library(self):
        deadline = time.monotonic() + 120.0
        while not OUTPUT.exists() and time.monotonic() < deadline:
            time.sleep(0.5)
        self.assertTrue(OUTPUT.exists(), "the evaluator wrote nothing")
        from_nodes = json.loads(OUTPUT.read_text())

        recording = record_condition(CONDITION, SEED, DURATION)
        poses, covariances = run_filter(recording, load_models()["learned"][0])
        np.testing.assert_allclose(from_nodes["poses"], poses, rtol=0, atol=1e-8)
        expected = metrics(recording, poses, covariances)
        for name, value in expected.items():
            self.assertAlmostEqual(from_nodes["metrics"][name], value, places=6)
