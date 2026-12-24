#!/usr/bin/env python3
"""Check that ROS 2 and the Python libraries of this project work together.

Run it inside the environment from environment.yml:

    micromamba run -n ros2-noise python scripts/check_environment.py

A publisher in a second process sends one message to a subscriber in this one,
then OpenCV draws an ArUco marker and detects it again. The exit code is 0 only
if every check passes.
"""

import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np
import rclpy
import scipy
from std_msgs.msg import String

TIMEOUT_S = 30.0
MARKER_ID = 7
MARKER_PX = 200
BORDER_PX = 50


def publish(topic, text, stop):
    """Publish the text on the topic until the subscriber has seen it."""
    rclpy.init()
    node = rclpy.create_node("check_publisher")
    publisher = node.create_publisher(String, topic, 10)
    deadline = time.monotonic() + TIMEOUT_S
    while not stop.is_set() and time.monotonic() < deadline:
        publisher.publish(String(data=text))
        time.sleep(0.1)
    node.destroy_node()
    rclpy.shutdown()


def check_publish_subscribe():
    """Receive a message that was published by another process."""
    token = uuid.uuid4().hex
    topic = f"/check_environment_{token}"
    received = []

    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    process = context.Process(target=publish, args=(topic, token, stop))

    rclpy.init()
    node = rclpy.create_node("check_subscriber")
    node.create_subscription(String, topic, lambda msg: received.append(msg.data), 10)
    process.start()
    try:
        deadline = time.monotonic() + TIMEOUT_S
        while not received and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        stop.set()
        process.join(TIMEOUT_S)
        if process.is_alive():
            process.terminate()
        node.destroy_node()
        rclpy.shutdown()

    if not received:
        raise RuntimeError(f"no message received within {TIMEOUT_S:.0f} s")
    if received[0] != token:
        raise RuntimeError(f"wrong message received: {received[0]!r}")
    if process.exitcode != 0:
        raise RuntimeError(f"publisher exited with code {process.exitcode}")
    return "message received from a second process"


def check_aruco():
    """Draw one marker and detect it, with the right id and corners."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, MARKER_ID, MARKER_PX)
    image = np.pad(marker, BORDER_PX, constant_values=255)

    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None or ids.ravel().tolist() != [MARKER_ID]:
        found = None if ids is None else ids.ravel().tolist()
        raise RuntimeError(f"expected marker {MARKER_ID}, found {found}")

    low, high = BORDER_PX, BORDER_PX + MARKER_PX - 1
    expected = np.array([[low, low], [high, low], [high, high], [low, high]])
    error = np.abs(corners[0].reshape(4, 2) - expected).max()
    if error > 1.0:
        raise RuntimeError(f"corners are off by {error:.2f} px")
    return f"marker {MARKER_ID} detected, corner error {error:.2f} px"


def check_tool(name):
    """Run a command line tool of this environment and return its version."""
    path = shutil.which(name, path=os.path.join(sys.prefix, "bin"))
    if path is None:
        raise RuntimeError(f"{name} is not installed in this environment")
    result = subprocess.run(
        [path, "--version"], capture_output=True, text=True, check=True
    )
    return (result.stdout or result.stderr).strip()


def main():
    distro = os.environ.get("ROS_DISTRO")
    print(f"Python {sys.version.split()[0]}, ROS_DISTRO={distro}")
    print(
        f"NumPy {np.__version__}, SciPy {scipy.__version__}, OpenCV {cv2.__version__}"
    )

    if distro != "jazzy":
        print("FAIL  ROS 2 Jazzy is not active")
        return 1

    checks = [
        ("publish/subscribe", check_publish_subscribe),
        ("ArUco", check_aruco),
        ("pytest", lambda: check_tool("pytest")),
        ("ruff", lambda: check_tool("ruff")),
    ]
    failed = 0
    for name, check in checks:
        try:
            print(f"ok    {name}: {check()}")
        except Exception as error:  # noqa: BLE001 - report every check
            print(f"FAIL  {name}: {error}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
