"""Compare the estimate with the true pose and write the metrics."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.node import Node

from markerloc.robot import DT
from markerloc.simulate import metrics

from .common import EVERY_MESSAGE, run, step_of


def planar(pose):
    """(x, y, heading) of a geometry_msgs Pose that only turns about z."""
    q = pose.orientation
    return [pose.position.x, pose.position.y, float(2 * np.arctan2(q.z, q.w))]


class Evaluator(Node):
    def __init__(self):
        super().__init__("evaluator")
        duration = self.declare_parameter("duration", 60.0).value
        self.output = self.declare_parameter("output", "metrics.json").value
        self.steps = int(round(duration / DT)) + 1
        self.truth, self.estimate = {}, {}
        self.done = False
        self.create_subscription(
            PoseStamped, "true_pose", self.on_truth, EVERY_MESSAGE
        )
        self.create_subscription(
            PoseWithCovarianceStamped, "pose", self.on_pose, EVERY_MESSAGE
        )

    def on_truth(self, message):
        self.truth[step_of(message.header.stamp)] = planar(message.pose)
        self.finish()

    def on_pose(self, message):
        covariance = np.reshape(message.pose.covariance, (6, 6))
        self.estimate[step_of(message.header.stamp)] = (
            planar(message.pose.pose),
            covariance[np.ix_([0, 1, 5], [0, 1, 5])],
        )
        self.finish()

    def finish(self):
        if self.done or min(len(self.truth), len(self.estimate)) < self.steps:
            return
        order = range(self.steps)
        truth = SimpleNamespace(poses=np.array([self.truth[i] for i in order]))
        poses = np.array([self.estimate[i][0] for i in order])
        covariances = np.array([self.estimate[i][1] for i in order])
        result = metrics(truth, poses, covariances)
        path = Path(self.output)
        part = path.with_suffix(".part")
        part.write_text(json.dumps({"metrics": result, "poses": poses.tolist()}))
        part.replace(path)
        self.get_logger().info(f"wrote {path}: {result}")
        self.done = True


def main():
    run(Evaluator)
