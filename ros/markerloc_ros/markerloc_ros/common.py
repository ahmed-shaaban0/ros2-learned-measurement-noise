"""Topics settings, time stamps and the life of a node."""

import cv2
import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from markerloc.robot import DT

# Nothing may be lost: the filter needs every reading, in order.
EVERY_MESSAGE = QoSProfile(
    history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE
)
# The same, and kept for subscribers that join late. For small messages.
KEPT = QoSProfile(
    history=HistoryPolicy.KEEP_ALL,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def stamp(step):
    """Time of one odometry step, counted from the start of the run."""
    nanoseconds = round(step * DT * 1e9)
    return Time(sec=nanoseconds // 10**9, nanosec=nanoseconds % 10**9)


def step_of(time):
    return round((time.sec + time.nanosec * 1e-9) / DT)


def run(node_class):
    cv2.setNumThreads(1)
    rclpy.init()
    node = node_class()
    try:
        while rclpy.ok() and not getattr(node, "done", False):
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
