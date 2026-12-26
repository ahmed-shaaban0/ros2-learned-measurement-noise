"""Extended Kalman filter on the wheel odometry and the detections.

The map of the markers and the initial pose are known: both come from the seed
of the run. Messages are used in the order of their steps, so the result does
not depend on which node was faster.
"""

import numpy as np
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import TransformBroadcaster

from markerloc.ekf import KalmanFilter
from markerloc.geometry import Camera
from markerloc.simulate import (
    CAMERA_EVERY,
    FILTER_WHEEL_VARIANCE,
    INITIAL_STD,
    make_world,
)

from .common import EVERY_MESSAGE, KEPT, run, stamp, step_of


class Localizer(Node):
    def __init__(self):
        super().__init__("localizer")
        seed = self.declare_parameter("seed", 20000).value
        duration = self.declare_parameter("duration", 60.0).value
        gate = self.declare_parameter("gate", 0.0).value  # 0 is no gate
        self.gate = gate if gate > 0 else None
        world = make_world(seed, duration)
        self.markers = {m.id: m for m in world.room.markers}
        self.kalman = KalmanFilter(
            world.start,
            np.diag(INITIAL_STD**2),
            world.wheel_base,
            FILTER_WHEEL_VARIANCE,
            Camera().offset,
        )
        self.step = 0
        self.readings, self.detections = {}, {}
        self.path = Path()
        self.path.header.frame_id = "map"
        self.pose = self.create_publisher(
            PoseWithCovarianceStamped, "pose", EVERY_MESSAGE
        )
        self.pose_path = self.create_publisher(Path, "estimated_path", 1)
        self.transforms = TransformBroadcaster(self)
        self.create_subscription(
            JointState, "wheel_odometry", self.on_odometry, EVERY_MESSAGE
        )
        self.create_subscription(
            Float64MultiArray, "detections", self.on_detections, KEPT
        )
        self.started = False

    def on_odometry(self, message):
        self.readings[step_of(message.header.stamp)] = message.position
        self.advance()

    def on_detections(self, message):
        self.detections[int(message.data[0])] = np.reshape(message.data[1:], (-1, 7))
        self.advance()

    def advance(self):
        """Use everything that is complete, one step at a time."""
        if not self.started:
            self.publish()
            self.started = True
        while True:
            step = self.step + 1
            has_image = step % CAMERA_EVERY == 0
            if step not in self.readings or (has_image and step not in self.detections):
                return
            self.kalman.predict(*self.readings.pop(step))
            if has_image:
                for row in self.detections.pop(step):
                    marker = self.markers.get(int(row[0]))
                    if marker is not None:
                        self.kalman.update(
                            row[1:4], marker, np.diag(row[4:7]), self.gate
                        )
            self.step = step
            self.publish()

    def publish(self):
        x, y, heading = (float(v) for v in self.kalman.pose)
        message = PoseWithCovarianceStamped()
        message.header.frame_id = "map"
        message.header.stamp = stamp(self.step)
        message.pose.pose.position.x, message.pose.pose.position.y = x, y
        message.pose.pose.orientation.z = float(np.sin(heading / 2))
        message.pose.pose.orientation.w = float(np.cos(heading / 2))
        # x, y and yaw are entries 0, 1 and 5 of the 6x6 covariance.
        full = np.zeros((6, 6))
        full[np.ix_([0, 1, 5], [0, 1, 5])] = self.kalman.covariance
        message.pose.covariance = full.ravel().tolist()
        self.pose.publish(message)
        self.path.poses.append(
            PoseStamped(header=message.header, pose=message.pose.pose)
        )
        self.pose_path.publish(self.path)

        transform = TransformStamped()
        transform.header = message.header
        transform.child_frame_id = "base_link"
        transform.transform.translation.x = x
        transform.transform.translation.y = y
        transform.transform.rotation = message.pose.pose.orientation
        self.transforms.sendTransform(transform)


def main():
    run(Localizer)
