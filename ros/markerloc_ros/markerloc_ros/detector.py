"""Find markers in each image and attach the predicted noise.

/detections is a Float64MultiArray: the step of the image, then for every
detection the marker id, range, bearing, relative heading and their three
variances. One message is sent for every image, also without detections.
"""

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from markerloc.detector import detect
from markerloc.geometry import Camera
from markerloc.noise import load_models

from .common import EVERY_MESSAGE, KEPT, run, step_of

NOISE_MODELS = ("fixed", "fixed_likelihood", "analytic", "learned")


class Detector(Node):
    def __init__(self):
        super().__init__("detector")
        name = self.declare_parameter("noise_model", "learned").value
        if name not in NOISE_MODELS:
            raise ValueError(f"noise_model must be one of {NOISE_MODELS}")
        self.noise = load_models()[name]
        if name == "learned":
            self.noise = self.noise[0]
        self.camera = Camera()
        self.publisher = self.create_publisher(Float64MultiArray, "detections", KEPT)
        self.create_subscription(Image, "camera/image", self.on_image, EVERY_MESSAGE)

    def on_image(self, message):
        image = np.frombuffer(bytes(message.data), np.uint8)
        image = image.reshape(message.height, message.width)
        data = [float(step_of(message.header.stamp))]
        for d in detect(image, self.camera):
            data += [float(d.id), *d.z.tolist(), *np.diag(self.noise(d)).tolist()]
        self.publisher.publish(Float64MultiArray(data=data))


def main():
    run(Detector)
