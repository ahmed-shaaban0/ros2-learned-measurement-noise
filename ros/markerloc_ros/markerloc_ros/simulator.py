"""The simulated robot: wheel odometry, camera images and the true pose.

/wheel_odometry is a JointState whose positions are the distances in metres that
the left and right wheels report for the last step.
"""

import numpy as np
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from visualization_msgs.msg import Marker, MarkerArray

from markerloc.conditions import schedule, true_camera
from markerloc.geometry import Camera
from markerloc.robot import DT
from markerloc.simulate import camera_image, make_world

from .common import EVERY_MESSAGE, KEPT, run, stamp


def wall_marker(marker, i):
    """A marker on the wall, for RViz."""
    message = Marker(ns="markers", id=i, type=Marker.CUBE, action=Marker.ADD)
    message.header.frame_id = "map"
    message.pose.position = Point(x=marker.x, y=marker.y, z=marker.z)
    message.pose.orientation.z = float(np.sin(marker.yaw / 2))
    message.pose.orientation.w = float(np.cos(marker.yaw / 2))
    message.scale.x, message.scale.y, message.scale.z = 0.02, marker.size, marker.size
    message.color.a = 1.0
    return message


class Simulator(Node):
    def __init__(self):
        super().__init__("simulator")
        seed = self.declare_parameter("seed", 20000).value
        duration = self.declare_parameter("duration", 60.0).value
        condition = self.declare_parameter("condition", "mix").value
        rate = self.declare_parameter("rate", 1.0).value  # 1 is real time
        self.world = make_world(seed, duration)
        self.schedule = schedule(condition, seed, duration)
        self.camera = true_camera(condition, Camera())
        self.step = 0
        self.waited = 0.0
        self.path = Path()
        self.path.header.frame_id = "map"

        self.clock = self.create_publisher(Clock, "clock", 10)
        self.odometry = self.create_publisher(
            JointState, "wheel_odometry", EVERY_MESSAGE
        )
        self.image = self.create_publisher(Image, "camera/image", EVERY_MESSAGE)
        self.truth = self.create_publisher(PoseStamped, "true_pose", EVERY_MESSAGE)
        self.truth_path = self.create_publisher(Path, "true_path", 1)
        walls = self.create_publisher(MarkerArray, "markers", KEPT)
        walls.publish(
            MarkerArray(
                markers=[wall_marker(m, i) for i, m in enumerate(self.world.room.markers)]
            )
        )
        self.period = DT / rate
        self.timer = self.create_timer(self.period, self.tick)

    def ready(self):
        """True one second after detector, localizer and evaluator listen."""
        listeners = (self.odometry, self.image, self.truth)
        if all(p.get_subscription_count() > 0 for p in listeners):
            self.waited += self.period
        return self.waited >= 1.0

    def publish_truth(self):
        message = PoseStamped()
        message.header.frame_id = "map"
        message.header.stamp = stamp(self.step)
        x, y, heading = self.world.poses[self.step]
        message.pose.position.x, message.pose.position.y = float(x), float(y)
        message.pose.orientation.z = float(np.sin(heading / 2))
        message.pose.orientation.w = float(np.cos(heading / 2))
        self.truth.publish(message)
        self.path.poses.append(message)
        self.truth_path.publish(self.path)

    def tick(self):
        if self.step == 0 and not self.ready():
            return
        if self.step == len(self.world.readings):
            self.timer.cancel()
            return
        if self.step == 0:
            self.publish_truth()
        self.step += 1
        self.clock.publish(Clock(clock=stamp(self.step)))
        odometry = JointState(name=["left", "right"])
        odometry.header.stamp = stamp(self.step)
        odometry.position = [float(v) for v in self.world.readings[self.step - 1]]
        self.odometry.publish(odometry)
        if self.step in self.world.image_seeds:
            picture = camera_image(
                self.world, self.step, self.schedule(self.step), self.camera
            )
            message = Image(
                height=picture.shape[0],
                width=picture.shape[1],
                encoding="mono8",
                step=picture.shape[1],
                data=picture.tobytes(),
            )
            message.header.frame_id = "camera"
            message.header.stamp = stamp(self.step)
            self.image.publish(message)
        self.publish_truth()


def main():
    run(Simulator)
